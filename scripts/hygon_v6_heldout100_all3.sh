#!/usr/bin/env bash
# Evaluate v6 (MM-TTCL-RCA) across all 3 heldout100 sets (N=300) + MathVista nomem ablation in parallel!
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
calroot="${MM_TTCL_V6_CALIBRATION_ROOT:?}"
port_base="${MM_TTCL_PORT_BASE:-20110}"

project="$runroot/project"
out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
mkdir -p "$out" "$out/thresholds"
cd "$project"

export MM_TTCL_SOURCE_ID="base-4e9465b-v6-rca-heldout100"
export MM_TTCL_CONTEXT_LIMIT=32768
export MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$deps:$project"

[[ "$(cat "$calroot/results/exit-code")" == 0 ]]
for name in mathvista_mc_v6_rule scienceqa_img_v6_rule textvqa_v6_rule; do
  [[ -s "$calroot/results/thresholds/${name}.json" ]] || { echo "missing frozen threshold: $name"; exit 2; }
  cp "$calroot/results/thresholds/${name}.json" "$out/thresholds/${name}.json"
done
sha256sum "$out"/thresholds/*.json > "$out/thresholds-sha256.txt"
sha256sum -c "$assets/model-sha256.txt" > "$out/rule-model-sha-check.log"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1

hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5 6 7; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done

python - "$port_base" <<'PY'
import socket, sys
base = int(sys.argv[1])
for port in range(base, base + 4):
    with socket.socket() as s:
        s.bind(('127.0.0.1', port))
PY

sampler_pid=''
stop_sampler() {
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
}
trap stop_sampler EXIT

(
  while true; do
    ts=$(date -Is)
    line="$ts"
    for d in 0 1 2 3 4 5 6 7; do
      u=$(hy-smi -d "$d" --showmemuse 2>/dev/null | sed -n 's/.*memory use (%): //p' | head -n1)
      line="$line hcu${d}=${u:-NA}%"
    done
    echo "$line" >> "$out/hcu-samples.log"
    sleep 10
  done
) &
sampler_pid=$!

worker() (
  set -euo pipefail
  name="$1"; dataset="$2"; splits="$3"; adj="$4"; device="$5"; port="$6"
  dir="$out/$name"
  mkdir -p "$dir"
  service_pid=''
  cleanup() {
    if [[ -n "$service_pid" ]]; then
      kill -- "-$service_pid" 2>/dev/null || true
      wait "$service_pid" 2>/dev/null || true
    fi
    hy-smi -d "$device" --showmemuse > "$dir/vlm-hcu-after.txt" 2>&1 || true
    hy-smi -d "$((device+4))" --showmemuse > "$dir/embedding-hcu-after.txt" 2>&1 || true
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  setsid env HIP_VISIBLE_DEVICES="$device" VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" \
    --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port "$port" --trust-remote-code \
    --gpu-memory-utilization 0.75 --max-model-len 32768 > "$dir/vllm.log" 2>&1 &
  service_pid=$!
  ready=0
  for _ in $(seq 1 600); do
    kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
    if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }

  extra_args=()
  if [[ "$adj" == contrastive_swap || "$adj" == rule_gated_swap ]]; then
    extra_args+=(--phase evaluation --threshold-file "$out/thresholds/${name}.json")
  else
    extra_args+=(--phase smoke --disable-threshold --disable-verifier)
  fi

  env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
    --inference "$splits/evaluation/inference.jsonl" --images "$splits/evaluation/images" --output "$dir/run" --dataset "$dataset" \
    --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
    --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
    --url "http://127.0.0.1:$port/v1" --count 100 --store evidence --query image_text \
    --rewrite-mode none --open-partition top_half \
    --rule-style contrastive_v2 --max-injected-per-kind 1 \
    --verifier-style method_transfer_v2 --evidence-injection text_only \
    --min-positive-support 3 --inject-gate disagreement --accept-gate always \
    --adjudicate "$adj" "${extra_args[@]}"

  cleanup
  service_pid=''
  python scripts/audit_rule_memory.py "$dir/run" --count 100 > "$dir/audit.json"
)

rule_mode="${MM_TTCL_V6_RULE_MODE:-rule_gated_swap}"
pids=(); names=()
specs=(
  "mathvista_mc_v6_rule:mathvista_mc:/data/cp-experiments/mm-ttcl-heldout100-mathvista-mc-20261212:${rule_mode}"
  "mathvista_mc_v6_nomem:mathvista_mc:/data/cp-experiments/mm-ttcl-heldout100-mathvista-mc-20261212:contrastive_swap_nomem"
  "scienceqa_img_v6_rule:scienceqa_img:/data/cp-experiments/mm-ttcl-heldout100-scienceqa-20261212:${rule_mode}"
  "textvqa_v6_rule:textvqa:/data/cp-experiments/mm-ttcl-heldout100-textvqa-20261212:${rule_mode}"
)
for i in "${!specs[@]}"; do
  IFS=':' read -r name dataset splits adj <<< "${specs[$i]}"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; worker "$name" "$dataset" "$splits" "$adj" "$i" "$((port_base+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi
done

stop_sampler
sampler_pid=''
hy-smi > "$out/hcu-after.txt" 2>&1 || true
echo "$status" > "$out/exit-code"
exit "$status"
