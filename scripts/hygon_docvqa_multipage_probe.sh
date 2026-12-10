#!/usr/bin/env bash
# Exactly one real full-document feasibility request; no labels or rules.
set -euo pipefail
r="${MM_TTCL_RUN_ROOT:?}";data="${MM_TTCL_DOCVQA_MULTIPAGE_INPUT:?}";old=/data/cp-experiments/tf-ttcl-hygon-20261124
out="$r/results";mkdir -p "$out";cd "$r/project";port=19780
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 MM_TTCL_SOURCE_ID=docvqa-multipage-probe
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
used=$(hy-smi -d 0 --showmemuse | sed -n 's/.*memory use (%): //p');[[ "$used" == 0 ]] || { echo "HCU 0 not idle: $used%";exit 2; }
python - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',19780))
PY
service_pid=''
cleanup(){ if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi;hy-smi -d 0 --showmemuse > "$out/hcu-after.txt" 2>&1 || true; }
trap cleanup EXIT;trap 'exit 130' INT;trap 'exit 143' TERM
setsid env HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
 --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 --max-model-len 65536 \
 --limit-mm-per-prompt '{"image":44}' > "$out/vllm.log" 2>&1 &
service_pid=$!;ready=0
for _ in $(seq 1 600);do kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited';exit 3; };if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null;then ready=1;break;fi;sleep 2;done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout';exit 4; }
python scripts/probe_docvqa_multipage.py --data "$data" --url "http://127.0.0.1:$port/v1" --output "$out/probe.json"
echo 'One full-document feasibility probe completed; no labels read.'
