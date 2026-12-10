#!/usr/bin/env bash
# One 50-item, label-free, MathVista multiple-choice exploratory stream.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}";project="$runroot/project";out="$runroot/results";data="${MM_TTCL_MATHVISTA_MC_INPUT:?}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124;port=19770
mkdir -p "$out";cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-mathvista-mc-direct MM_TTCL_CONTEXT_LIMIT=32768 MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
smoke="${MM_TTCL_MATHVISTA_MC_SMOKE_ROOT:?}"
[[ "$(cat "$smoke/results/exit-code")" == 0 ]]
python scripts/audit_mathvista_mc.py "$smoke/results/run" --count 20 > "$out/prior-smoke-audit.json"
python - "$smoke/project" "$project" "$data" "$smoke/input" <<'PY2'
import hashlib,json,sys
from pathlib import Path
s,p,d,old=map(Path,sys.argv[1:])
def fp(root):
 files=sorted((root/'core/multimodal').glob('*.py'))+sorted((root/'core/source/prompts').rglob('*.md'))+[root/'scripts/run_mm_direct.py']
 return [(str(f.relative_to(root)),hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
if fp(s)!=fp(p):raise SystemExit('Inference source differs from smoke')
m=json.loads((d/'manifest.json').read_text());previous=json.loads((old/'manifest.json').read_text())
if hashlib.sha256((old/'manifest.json').read_bytes()).hexdigest() not in m['exclusion_manifest_sha256'] or set(m['ordered_ids'])&set(previous['ordered_ids']) or set(m['image_sha256'])&set(previous['image_sha256']):raise SystemExit('Development overlaps smoke')
PY2
python - "$data" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels
p=Path(sys.argv[1]);m=json.loads((p/'manifest.json').read_text());raw=(p/'inference.jsonl').read_bytes()
if m['labels_read'] is not False or m['count']!=50 or m['subset']!='50 multiple-choice questions with 2-5 options disjoint from previous inputs':raise SystemExit('Invalid smoke data')
if hashlib.sha256(raw).hexdigest()!=m['inference_sha256']:raise SystemExit('Input hash mismatch')
for line in raw.splitlines():reject_labels(json.loads(line))
PY
hy-smi > "$out/hcu-before.txt"
for device in 0 1;do used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p');[[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%";exit 2; };done
python - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',19770))
PY
service_pid=''
cleanup(){
 if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi
 hy-smi > "$out/hcu-after.txt" 2>&1 || true
}
trap cleanup EXIT;trap 'exit 130' INT;trap 'exit 143' TERM
setsid env HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" \
 --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port "$port" --trust-remote-code \
 --gpu-memory-utilization 0.75 --max-model-len 32768 > "$out/vllm.log" 2>&1 &
service_pid=$!;ready=0
for _ in $(seq 1 600);do
 kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited';exit 3; }
 if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null;then ready=1;break;fi
 sleep 2
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout';exit 4; }
env HIP_VISIBLE_DEVICES=1 python scripts/run_mm_direct.py \
 --inference "$data/inference.jsonl" --images "$data/images" --output "$out/run" --dataset mathvista_mc \
 --embedding "$old/embedding" --embedding-device cuda --count 50 --url "http://127.0.0.1:$port/v1"
cleanup;service_pid=''
python scripts/audit_mathvista_mc.py "$out/run" --count 50 > "$out/audit.json"
echo 'Fifty-item MathVista multiple-choice stream completed and audited; no labels read.'
