#!/usr/bin/env bash
# Cross-model Wave 2: Generic VLM backbone on ScienceQA Hard-Skill Continual (cal50 -> eval100 purity & 2x2 order control).
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
vlm_dir="${MM_TTCL_VLM_DIR:?}"
vlm_name="${MM_TTCL_VLM_NAME:?}"
port_base="${MM_TTCL_PORT_BASE:-20530}"
max_model_len="${MM_TTCL_CONTEXT_LIMIT:-32768}"

project="$runroot/project"
out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
splits="${MM_TTCL_SPLITS_DIR:-/data/cp-experiments/mm-ttcl-continual-scienceqa-20261212}"
eval_count="${MM_TTCL_EVAL_COUNT:-100}"
eval4_mode="${MM_TTCL_EVAL4_ARM:-unanimous_shuf}"
mkdir -p "$out" "$out/thresholds"
cd "$project"

export MM_TTCL_SOURCE_ID="base-crossmodel-sqa-continual"
export MM_TTCL_CONTEXT_LIMIT="$max_model_len"
export MM_TTCL_CANDIDATE_MAX_TOKENS="${MM_TTCL_CANDIDATE_MAX_TOKENS:-1024}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$deps:$project"

sha256sum -c "$assets/model-sha256.txt" > "$out/rule-model-sha-check.log"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1

hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5 6 7; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done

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

run_worker() (
  set -euo pipefail
  name="$1"; split_sub="$2"; count="$3"; phase="$4"; mode="$5"; th_name="$6"; device="$7"; port="$8"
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

  setsid env HIP_VISIBLE_DEVICES="$device" VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$vlm_dir" \
    --served-model-name "$vlm_name" --host 127.0.0.1 --port "$port" --trust-remote-code \
    --gpu-memory-utilization 0.78 --max-model-len "$max_model_len" \
    > "$dir/vllm.log" 2>&1 &
  service_pid=$!
  ready=0
  for _ in $(seq 1 600); do
    kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
    if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }

  args=(
    --inference "$splits/$split_sub/inference.jsonl" --images "$splits/$split_sub/images" --output "$dir/run"
    --dataset scienceqa_img --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B"
    --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$vlm_dir"
    --vlm-name "$vlm_name" --vlm-revision auto
    --url "http://127.0.0.1:$port/v1" --count "$count" --store evidence --query image_text
    --phase "$phase" --rewrite-mode none --open-partition top_half
    --max-injected-per-kind 1 --verifier-style method_transfer_v2 --evidence-injection text_only
    --inject-gate disagreement
  )
  if [[ "$mode" == unanimous_pool10 ]]; then
    args+=(--rule-style visual_checklist_v3 --min-positive-support 5 --accept-gate always --fusion pool10_hard_rule --write-scope unanimous_only)
  elif [[ "$mode" == hard_pool10 ]]; then
    args+=(--rule-style visual_checklist_v3 --min-positive-support 6 --accept-gate always --fusion pool10_hard_rule --write-scope hard_only)
  else
    args+=(--disable-threshold --disable-verifier --rule-style visual_checklist_v3 --min-positive-support 5 --accept-gate always --fusion pool10_sc --write-scope unanimous_only)
  fi
  if [[ "$phase" == evaluation ]]; then
    args+=(--threshold-file "$out/thresholds/${th_name}.json")
  fi

  env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py "${args[@]}"

  cleanup
  service_pid=''
  python scripts/audit_rule_memory.py "$dir/run" --count "$count" > "$dir/audit.json"
  if [[ "$phase" == calibration ]]; then
    python scripts/freeze_rule_threshold.py \
      --calibration "$dir/run" \
      --evaluation-inference "$splits/evaluation/inference.jsonl" \
      --output "$out/thresholds/${th_name}.json" > "$dir/threshold.log"
  fi
)

echo "=== PHASE 1: CALIBRATION (2 parallel) ==="
cal_specs=(
  "cal_unanimous_pool10:calibration:50:calibration:unanimous_pool10:unanimous_pool10"
  "cal_hard_pool10:calibration:50:calibration:hard_pool10:hard_pool10"
)
pids=(); names=()
for i in "${!cal_specs[@]}"; do
  IFS=':' read -r name split_sub count phase mode th_name <<< "${cal_specs[$i]}"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; run_worker "$name" "$split_sub" "$count" "$phase" "$mode" "$th_name" "$i" "$((port_base+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "CAL FAILED: ${names[$i]}"; echo 1 > "$out/exit-code"; exit 1; }
  echo "${names[$i]} passed"
done

echo "=== PHASE 2: EVALUATION (4 parallel, N=$eval_count) ==="
if [[ "$eval4_mode" == hard_shuf ]]; then
  eval4_spec="eval_hard_pool10_shuffled:evaluation_shuffled:${eval_count}:evaluation:hard_pool10:hard_pool10"
else
  eval4_spec="eval_unanimous_pool10_shuffled:evaluation_shuffled:${eval_count}:evaluation:unanimous_pool10:unanimous_pool10"
fi
eval_specs=(
  "eval_sc10:evaluation:${eval_count}:smoke:sc10:none"
  "eval_hard_pool10_recurrent:evaluation:${eval_count}:evaluation:hard_pool10:hard_pool10"
  "eval_unanimous_pool10_recurrent:evaluation:${eval_count}:evaluation:unanimous_pool10:unanimous_pool10"
  "$eval4_spec"
)
pids=(); names=()
for i in "${!eval_specs[@]}"; do
  IFS=':' read -r name split_sub count phase mode th_name <<< "${eval_specs[$i]}"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; run_worker "$name" "$split_sub" "$count" "$phase" "$mode" "$th_name" "$i" "$((port_base+10+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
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
