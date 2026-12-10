#!/usr/bin/env bash
# Two independent online streams over an already viewed MathVista exploratory subset.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"; data="${MM_TTCL_MATHVISTA_INPUT:?}"; smoke="${MM_TTCL_MATHVISTA_SMOKE_ROOT:?}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124;project="$runroot/project";out="$runroot/results";count=50
mkdir -p "$out";cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-mathvista-freeform-direct MM_TTCL_CONTEXT_LIMIT=32768 MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
[[ "$(cat "$smoke/results/exit-code")" == 0 ]]
python scripts/audit_mm_smoke.py "$smoke/results/run" --count 20 > "$out/prior-smoke-audit.json"
python - "$smoke/project" "$project" "$data" "$smoke/input" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels
s,p,d,old=map(Path,sys.argv[1:])
def fp(root):
 files=sorted((root/'core/multimodal').glob('*.py'))+sorted((root/'core/source/prompts').rglob('*.md'))+[root/'scripts/run_mm_direct.py']
 return [(str(f.relative_to(root)),hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
if fp(s)!=fp(p): raise SystemExit('Smoke inference source differs')
m=json.loads((d/'manifest.json').read_text());raw=(d/'inference.jsonl').read_bytes()
oldm=json.loads((old/'manifest.json').read_text())
if m['labels_read'] is not False or m['count']!=50 or m['subset']!='50 integer free-form questions disjoint from prior smoke' or hashlib.sha256(raw).hexdigest()!=m['inference_sha256']: raise SystemExit('Input mismatch')
if m['exclusion_manifest_sha256']!=hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest() or set(m['ordered_ids'])&set(oldm['ordered_ids']) or set(m['image_sha256'])&set(oldm['image_sha256']):raise SystemExit('Input overlap with smoke')
for line in raw.splitlines():reject_labels(json.loads(line))
PY
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
for device in 0 1 4 5;do used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p'); [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%";exit 2; };done
python - <<'PY'
import socket
for port in (19750,19751):
 with socket.socket() as s:s.bind(('127.0.0.1',port))
PY
worker() (
 set -euo pipefail
 partition="$1";device="$2";embed="$3";port="$4";dir="$out/$partition";mkdir -p "$dir";service_pid=''
 cleanup(){
  if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi
  hy-smi -d "$device" --showmemuse > "$dir/hcu-after.txt" 2>&1 || true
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
 env HIP_VISIBLE_DEVICES="$embed" python scripts/run_mm_direct.py --inference "$data/inference.jsonl" --images "$data/images" \
  --output "$dir/run" --dataset mathvista_freeform --embedding "$old/embedding" --embedding-device cuda --count "$count" \
  --rewrite-mode baseline --open-partition "$partition" --url "http://127.0.0.1:$port/v1"
 cleanup;service_pid=''
 python scripts/audit_mm_smoke.py "$dir/run" --count "$count" > "$dir/audit.json"
)
pids=();names=()
for item in top_half:0:4:19750 cosine_0_5:1:5:19751;do
 IFS=: read -r name device embed port <<< "$item";dir="$out/$name";mkdir -p "$dir"
 (set +e;echo "START=$(date -Is)";worker "$name" "$device" "$embed" "$port";rc=$?;echo "END=$(date -Is)";echo "EXIT_CODE=$rc";echo "$rc" > "$dir/exit-code";exit "$rc") > "$dir/worker.log" 2>&1 &
 pids+=("$!");names+=("$name")
done
status=0
for i in "${!pids[@]}";do if wait "${pids[$i]}";then echo "${names[$i]} passed";else echo "${names[$i]} failed";status=1;fi;done
hy-smi > "$out/hcu-after.txt" 2>&1 || true
[[ "$status" == 0 ]] || exit "$status"
python scripts/audit_mathvista_pair.py "$out" "$data" --count "$count" > "$out/pair-audit.json"
echo 'Both streams completed and audited; labels have not been read.'
