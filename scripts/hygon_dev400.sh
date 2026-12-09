#!/usr/bin/env bash
# Exploratory paired direct-transfer streams; labels are never opened here.
set -euo pipefail
old=/data/cp-experiments/tf-ttcl-hygon-20261124
smoke="${MM_TTCL_SMOKE_ROOT:-/data/cp-experiments/mm-ttcl-open-v2-ctx32768-20261208}"
project="$smoke/project"
out="${MM_TTCL_DEV_ROOT:-/data/cp-experiments/mm-ttcl-open-v2-dev400-20261208}"
port=19527
export MM_TTCL_CONTEXT_LIMIT="${MM_TTCL_CONTEXT_LIMIT:-32768}"
mkdir -p "$out"
cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-worktree-archive
[[ "$(cat "$smoke/results/exit-code")" == 0 ]]
python scripts/audit_mm_smoke.py "$smoke/results/scienceqa_smoke20" > "$out/smoke-scienceqa-audit.json"
python scripts/audit_mm_smoke.py "$smoke/results/textvqa_smoke20" > "$out/smoke-textvqa-audit.json"
python - "$smoke/results" "$MM_TTCL_CONTEXT_LIMIT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); limit = int(sys.argv[2])
for name in ('scienceqa_smoke20', 'textvqa_smoke20'):
    if json.loads((root / name / 'manifest.json').read_text())['context_limit'] != limit:
        raise SystemExit('Smoke and development context limits differ')
probe = json.loads((root / 'large-image-probe.json').read_text())
if probe['context_limit'] != limit or probe['status'] != 'passed':
    raise SystemExit('Large image context probe did not pass')
PY
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
python - "$port" <<'PY'
import socket, sys
with socket.socket() as s: s.bind(('127.0.0.1', int(sys.argv[1])))
PY
hy-smi > "$out/hcu-before.txt"
used=$(hy-smi -d 0 --showmemuse | sed -n 's/.*memory use (%): //p')
[[ "$used" == 0 ]] || { echo "HCU 0 is not idle: memory use $used%"; exit 2; }
service_pid=''
cleanup() {
  if [[ -n "$service_pid" ]]; then
    kill -- "-$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
  fi
  hy-smi > "$out/hcu-after.txt" 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
setsid env HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 \
  vllm serve "$old/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 \
  --max-model-len "$MM_TTCL_CONTEXT_LIMIT" > "$out/vllm.log" 2>&1 &
service_pid=$!
ready=0
for _ in $(seq 1 600); do
  kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
  if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then ready=1; break; fi
  sleep 2
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }
data="$old/project/data/multimodal/scienceqa_modelscope_train"
python scripts/run_mm_direct.py --inference "$data/dev400_tf_ttcl_mm_direct.inference.jsonl" \
  --images "$data/images" --output "$out/scienceqa" --dataset scienceqa_img \
  --embedding "$old/embedding" --count 400 --url "http://127.0.0.1:$port/v1"
data="$old/project/data/multimodal/textvqa_train_tf_ttcl_mm_direct"
python scripts/run_mm_direct.py --inference "$data/inference.jsonl" --images "$data/images" \
  --output "$out/textvqa" --dataset textvqa --embedding "$old/embedding" \
  --count 400 --url "http://127.0.0.1:$port/v1"
cleanup
service_pid=''
python scripts/audit_mm_smoke.py "$out/scienceqa" --count 400 > "$out/scienceqa-audit.json"
python scripts/audit_mm_smoke.py "$out/textvqa" --count 400 > "$out/textvqa-audit.json"
echo 'Completed both exploratory streams and label-free audits; no labels opened.'
