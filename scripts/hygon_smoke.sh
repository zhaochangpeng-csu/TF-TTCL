#!/usr/bin/env bash
# One sequential, label-free ScienceQA and TextVQA smoke; owns only its service.
set -euo pipefail
root=/data/cp-experiments/tf-ttcl-hygon-20261124
runroot="${MM_TTCL_RUN_ROOT:-/data/cp-experiments/mm-ttcl-20261207}"
project="$runroot/project"
out="$runroot/results"
port=19527
device=0
export MM_TTCL_CONTEXT_LIMIT="${MM_TTCL_CONTEXT_LIMIT:-32768}"
mkdir -p "$out"
cd "$project"
export MM_TTCL_SOURCE_ID="base-4e9465b-worktree-archive"
python -m unittest discover -s tests -v >"$out/unit-tests.log" 2>&1
python - "$port" <<'PY'
import socket, sys
s = socket.socket()
s.bind(('127.0.0.1', int(sys.argv[1])))
s.close()
PY
service_pid=''
cleanup() {
  if [[ -n "$service_pid" ]]; then
    kill -- "-$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
  fi
  hy-smi >"$out/hcu-after.txt" 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
hy-smi >"$out/hcu-before.txt"
used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
[[ "$used" == 0 ]] || { echo "HCU $device is not idle: memory use $used%"; exit 2; }
setsid env HIP_VISIBLE_DEVICES="$device" VLLM_USE_FLASHINFER_SAMPLER=0 \
  vllm serve "$root/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 \
  --max-model-len "$MM_TTCL_CONTEXT_LIMIT" >"$out/vllm.log" 2>&1 &
service_pid=$!
ready=0
for _ in $(seq 1 600); do
  kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
  if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then ready=1; break; fi
  sleep 2
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }
data="$root/project/data/multimodal/scienceqa_modelscope_train"
python scripts/run_mm_direct.py --inference "$data/dev400_tf_ttcl_mm_direct.inference.jsonl" \
  --images "$data/images" --output "$out/scienceqa_smoke20" --dataset scienceqa_img \
  --embedding "$root/embedding" --count 20 --url "http://127.0.0.1:$port/v1"
data="$root/project/data/multimodal/textvqa_train_tf_ttcl_mm_direct"
python scripts/run_mm_direct.py --inference "$data/inference.jsonl" --images "$data/images" \
  --output "$out/textvqa_smoke20" --dataset textvqa --embedding "$root/embedding" \
  --count 20 --url "http://127.0.0.1:$port/v1"
python scripts/probe_hcu_context.py --inference "$data/inference.jsonl" --images "$data/images" \
  --index 173 --url "http://127.0.0.1:$port/v1" --output "$out/large-image-probe.json"
echo 'Both smoke streams completed; labels not read.'
