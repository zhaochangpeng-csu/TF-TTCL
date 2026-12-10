#!/usr/bin/env bash
# One independent ScienceQA development stream, using explicitly assigned idle HCUs.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}";project="$runroot/project";out="$runroot/results"
store="${MM_TTCL_STORE:?}";query="${MM_TTCL_QUERY:?}";device="${MM_TTCL_VLM_DEVICE:?}";embed="${MM_TTCL_EMBED_DEVICE:?}";port="${MM_TTCL_PORT:?}"
smoke="${MM_TTCL_RULE_SMOKE_ROOT:?}";splits=/data/cp-experiments/mm-ttcl-rule-scienceqa-splits-20261210
old=/data/cp-experiments/tf-ttcl-hygon-20261124;assets=/data/cp-experiments/mm-ttcl-assets-20261210
[[ "$store" == text || "$store" == evidence ]];[[ "$query" == text || "$query" == image_text ]];[[ "$device" != "$embed" ]]
dir="$out/scienceqa_img_${store}_${query}";mkdir -p "$dir";cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-rule-memory MM_TTCL_CONTEXT_LIMIT=32768 MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$project"
[[ "$(cat "$smoke/exit-code")" == 0 ]]
python - "$splits" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text());a,b=m['splits']['calibration'],m['splits']['evaluation']
if m['answer_values_extracted'] is not False or a['count']!=50 or b['count']!=50:raise SystemExit('Invalid split or label isolation')
for key in ('ids','image_sha256'):
 if set(a[key])&set(b[key]):raise SystemExit('Development/evaluation overlap: '+key)
for name in ('calibration','evaluation'):
 raw=(p/name/'inference.jsonl').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=m['splits'][name]['inference_sha256']:raise SystemExit('Input hash mismatch')
 for line in raw.splitlines():reject_labels(json.loads(line))
PY
sha256sum -c "$assets/model-sha256.txt" > "$dir/rule-model-sha-check.log"
for dev in "$device" "$embed";do
 used=$(hy-smi -d "$dev" --showmemuse | sed -n 's/.*memory use (%): //p')
 [[ "$used" == 0 ]] || { echo "HCU $dev not idle: $used%";exit 2; }
done
python - "$port" <<'PY'
import socket,sys
with socket.socket() as s:s.bind(('127.0.0.1',int(sys.argv[1])))
PY
service_pid=''
cleanup(){
 if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi
 hy-smi -d "$device" --showmemuse > "$dir/vlm-hcu-after.txt" 2>&1 || true
 hy-smi -d "$embed" --showmemuse > "$dir/embedding-hcu-after.txt" 2>&1 || true
}
trap cleanup EXIT;trap 'exit 130' INT;trap 'exit 143' TERM
setsid env HIP_VISIBLE_DEVICES="$device" VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" \
 --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port "$port" --trust-remote-code \
 --gpu-memory-utilization 0.75 --max-model-len 32768 > "$dir/vllm.log" 2>&1 &
service_pid=$!;ready=0
for _ in $(seq 1 600);do
 kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited';exit 3; }
 if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null;then ready=1;break;fi
 sleep 2
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout';exit 4; }
env HIP_VISIBLE_DEVICES="$embed" python scripts/run_rule_memory.py \
 --inference "$splits/calibration/inference.jsonl" --images "$splits/calibration/images" --output "$dir/run" --dataset scienceqa_img \
 --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" --official-code "$assets/Qwen3-VL-Embedding-repo" \
 --vlm-model "$old/modelscope_test" --url "http://127.0.0.1:$port/v1" --count 50 --store "$store" --query "$query" --phase calibration
cleanup;service_pid=''
python scripts/audit_rule_memory.py "$dir/run" --count 50 > "$dir/audit.json"
