#!/usr/bin/env bash
# Twenty unlabelled samples combining rule evidence with real image rewrites.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"; project="$runroot/project"; out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
mkdir -p "$out"; cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-rule-memory MM_TTCL_CONTEXT_LIMIT=32768
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$project"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
for device in 0 1; do
 used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
 [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done
python - <<'PY'
import socket
with socket.socket() as s: s.bind(('127.0.0.1',19640))
PY
service_pid=''
cleanup() {
 if [[ -n "$service_pid" ]]; then kill -- "-$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true; fi
 hy-smi > "$out/hcu-after.txt" 2>&1 || true
}
trap cleanup EXIT;trap 'exit 130' INT;trap 'exit 143' TERM
setsid env HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" \
 --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port 19640 --trust-remote-code \
 --gpu-memory-utilization 0.75 --max-model-len 32768 > "$out/vllm.log" 2>&1 &
service_pid=$!
ready=0
for _ in $(seq 1 600); do
 kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
 if curl --silent --max-time 2 --fail http://127.0.0.1:19640/health >/dev/null; then ready=1; break; fi
 sleep 2
done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }
data="$old/project/data/multimodal/textvqa_train_tf_ttcl_mm_direct"
extra=()
if [[ "${MM_TTCL_DISABLE_VERIFIER:-0}" == 1 ]]; then extra+=(--disable-verifier); fi
env HIP_VISIBLE_DEVICES=1 python scripts/run_rule_memory.py \
 --inference "$data/inference.jsonl" --images "$data/images" --output "$out/run" --dataset textvqa \
 --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
 --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
 --url http://127.0.0.1:19640/v1 --count 20 --store evidence --query image_text --rewrite-mode image --phase smoke "${extra[@]}"
cleanup;service_pid=''
python scripts/audit_rule_memory.py "$out/run" --count 20 > "$out/audit.json"
echo 'Twenty-sample image-rewrite rule provenance smoke passed.'
