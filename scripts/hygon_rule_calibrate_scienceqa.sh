#!/usr/bin/env bash
# Four independent rule streams; thresholds use dev VLM judgments only.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"; project="$runroot/project"; out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
splits=/data/cp-experiments/mm-ttcl-rule-scienceqa-splits-20261210
smoke="${MM_TTCL_RULE_SMOKE_ROOT:?}"
rewrite_smoke="${MM_TTCL_RULE_REWRITE_SMOKE_ROOT:?}"
mkdir -p "$out";cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-rule-memory MM_TTCL_CONTEXT_LIMIT=32768 MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$project"
[[ "$(cat "$smoke/exit-code")" == 0 && "$(cat "$rewrite_smoke/exit-code")" == 0 ]]
python - "$splits" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text())
if m['answer_values_extracted'] is not False:raise SystemExit('Data labels were extracted')
a,b=m['splits']['calibration'],m['splits']['evaluation']
if a['count']!=50 or b['count']!=50:raise SystemExit('Need 50 independent items per split')
for key in ('ids','image_sha256'):
 if set(a[key]) & set(b[key]):raise SystemExit('Split overlap: '+key)
for name in ('calibration','evaluation'):
 raw=(p/name/'inference.jsonl').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=m['splits'][name]['inference_sha256']:raise SystemExit('Split input changed')
 for line in raw.splitlines():reject_labels(json.loads(line))
PY
sha256sum -c "$assets/model-sha256.txt" > "$out/rule-model-sha-check.log"
sha256sum "$assets/model-sha256.txt" > "$out/rule-model-manifest-sha256.txt"
sha256sum "$assets/Qwen3-VL-Embedding-repo/src/models/qwen3_vl_embedding.py" > "$out/official-code-sha256.txt"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5 6 7; do
 used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
 [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%";exit 2; }
done
python - <<'PY'
import socket
for port in range(19650,19654):
 with socket.socket() as s:s.bind(('127.0.0.1',port))
PY
worker() (
 set -euo pipefail
 store="$1";query="$2";device="$3";port="$4";dir="$out/scienceqa_img_${store}_${query}";mkdir -p "$dir";service_pid=''
 cleanup(){
  if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi
  hy-smi -d "$device" --showmemuse > "$dir/vlm-hcu-after.txt" 2>&1 || true
  hy-smi -d "$((device+4))" --showmemuse > "$dir/embedding-hcu-after.txt" 2>&1 || true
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
 env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
  --inference "$splits/calibration/inference.jsonl" --images "$splits/calibration/images" --output "$dir/run" --dataset scienceqa_img \
  --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
  --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
  --url "http://127.0.0.1:$port/v1" --count 50 --store "$store" --query "$query" --phase calibration
 cleanup;service_pid=''
 python scripts/audit_rule_memory.py "$dir/run" --count 50 > "$dir/audit.json"
)
pids=();names=()
for item in text:text text:image_text evidence:text evidence:image_text;do
 store="${item%:*}";query="${item#*:}";i=${#pids[@]};name="scienceqa_img_${store}_${query}";mkdir -p "$out/$name"
 (set +e;echo "START=$(date -Is)";worker "$store" "$query" "$i" "$((19650+i))";rc=$?;echo "END=$(date -Is)";echo "EXIT_CODE=$rc";echo "$rc" > "$out/$name/exit-code";exit "$rc") > "$out/$name/worker.log" 2>&1 &
 pids+=("$!");names+=("$name")
done
status=0
for i in "${!pids[@]}";do if wait "${pids[$i]}";then echo "${names[$i]} passed";else echo "${names[$i]} failed";status=1;fi;done
hy-smi > "$out/hcu-after.txt" 2>&1 || true
[[ "$status" == 0 ]] || exit "$status"
mkdir "$out/thresholds"
for name in "${names[@]}";do
 python scripts/freeze_rule_threshold.py --calibration "$out/$name/run" \
  --evaluation-inference "$splits/evaluation/inference.jsonl" \
  --output "$out/thresholds/$name.json" > "$out/thresholds/$name.log"
done
echo 'All development-only thresholds frozen against VLM applicability judgments; no benchmark targets read.'
