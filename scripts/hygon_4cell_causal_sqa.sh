#!/usr/bin/env bash
# Phase 1: Complete 4-Cell Quantitative Causal Decomposition (Stage 1 Abstraction x Stage 2 Verification x Stage 3 Execution)
# Runs Cell 3 (8B Abs + 8B Ver + 3B Exec) and Cell 4 (3B Abs + 8B Ver + 8B Exec) on ScienceQA Hard-Skill Continual (cal50 -> eval100).
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
dir_3b="${MM_TTCL_3B_DIR:-/data/cp-experiments/models/Qwen2.5-VL-3B-Instruct}"
name_3b="${MM_TTCL_3B_NAME:-Qwen/Qwen2.5-VL-3B-Instruct}"
dir_8b="${MM_TTCL_8B_DIR:-/data/cp-experiments/models/Qwen3-VL-8B-Instruct}"
name_8b="${MM_TTCL_8B_NAME:-Qwen/Qwen3-VL-8B-Instruct}"
port_base="${MM_TTCL_PORT_BASE:-20810}"
max_model_len="${MM_TTCL_CONTEXT_LIMIT:-32768}"

project="$runroot/project"
out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
splits=/data/cp-experiments/mm-ttcl-continual-scienceqa-20261212
mkdir -p "$out" "$out/thresholds" "$out/services"
cd "$project"

export MM_TTCL_SOURCE_ID="base-4cell-causal-sqa-continual"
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

service_pids=()
sampler_pid=''
cleanup_all() {
  for spid in "${service_pids[@]}"; do
    if [[ -n "$spid" ]]; then
      kill -- "-$spid" 2>/dev/null || true
      wait "$spid" 2>/dev/null || true
    fi
  done
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
  hy-smi > "$out/hcu-after.txt" 2>&1 || true
}
trap cleanup_all EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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

start_vllm() {
  local tag="$1" dev="$2" mdir="$3" mname="$4" port="$5"
  setsid env HIP_VISIBLE_DEVICES="$dev" VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$mdir" \
    --served-model-name "$mname" --host 127.0.0.1 --port "$port" --trust-remote-code \
    --gpu-memory-utilization 0.78 --max-model-len "$max_model_len" \
    > "$out/services/${tag}.log" 2>&1 &
  service_pids+=("$!")
}

wait_vllm() {
  local tag="$1" port="$2" spid="$3"
  for _ in $(seq 1 600); do
    kill -0 "$spid" 2>/dev/null || { echo "vLLM $tag exited early"; exit 3; }
    if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then
      echo "vLLM $tag ready on :$port"
      return 0
    fi
    sleep 2
  done
  echo "vLLM $tag timeout"
  exit 4
}

echo "=== STARTING 2x 3B (HCU 0,1) + 2x 8B (HCU 2,3) ==="
p_3b0=$((port_base+0)); p_3b1=$((port_base+1))
p_8b0=$((port_base+10)); p_8b1=$((port_base+11))
start_vllm "m3b_0" 0 "$dir_3b" "$name_3b" "$p_3b0"
start_vllm "m3b_1" 1 "$dir_3b" "$name_3b" "$p_3b1"
start_vllm "m8b_0" 2 "$dir_8b" "$name_8b" "$p_8b0"
start_vllm "m8b_1" 3 "$dir_8b" "$name_8b" "$p_8b1"

wait_vllm "m3b_0" "$p_3b0" "${service_pids[0]}"
wait_vllm "m3b_1" "$p_3b1" "${service_pids[1]}"
wait_vllm "m8b_0" "$p_8b0" "${service_pids[2]}"
wait_vllm "m8b_1" "$p_8b1" "${service_pids[3]}"

# cell3: Exec=3B, Ver=8B, Abs=8B
# cell4: Exec=8B, Ver=8B, Abs=3B
run_worker() (
  set -euo pipefail
  name="$1"; cell="$2"; split_sub="$3"; count="$4"; phase="$5"; mode="$6"; th_name="$7"; emb_dev="$8"; p3="$9"; p8="${10}"
  dir="$out/$name"
  mkdir -p "$dir"
  if [[ "$cell" == cell3 ]]; then
    s_dir="$dir_3b"; s_name="$name_3b"; s_port="$p3"
    v_dir="$dir_8b"; v_name="$name_8b"; v_port="$p8"
    sum_dir="$dir_8b"; sum_name="$name_8b"; sum_port="$p8"
  elif [[ "$cell" == cell4 ]]; then
    s_dir="$dir_8b"; s_name="$name_8b"; s_port="$p8"
    v_dir="$dir_8b"; v_name="$name_8b"; v_port="$p8"
    sum_dir="$dir_3b"; sum_name="$name_3b"; sum_port="$p3"
  else
    echo "Unknown cell: $cell"; exit 5
  fi
  args=(
    --inference "$splits/$split_sub/inference.jsonl" --images "$splits/$split_sub/images" --output "$dir/run"
    --dataset scienceqa_img --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B"
    --official-code "$assets/Qwen3-VL-Embedding-repo"
    --vlm-model "$s_dir" --vlm-name "$s_name" --vlm-revision auto --url "http://127.0.0.1:$s_port/v1"
    --verifier-url "http://127.0.0.1:$v_port/v1" --verifier-model "$v_dir" --verifier-name "$v_name" --verifier-revision auto
    --summarizer-url "http://127.0.0.1:$sum_port/v1" --summarizer-model "$sum_dir" --summarizer-name "$sum_name" --summarizer-revision auto
    --count "$count" --store evidence --query image_text
    --phase "$phase" --rewrite-mode none --open-partition top_half
    --max-injected-per-kind 1 --verifier-style method_transfer_v2 --evidence-injection text_only
    --inject-gate disagreement
  )
  if [[ "$mode" == unanimous_pool10 ]]; then
    args+=(--rule-style visual_checklist_v3 --min-positive-support 5 --accept-gate always --fusion pool10_hard_rule --write-scope unanimous_only)
  elif [[ "$mode" == hard_pool10 ]]; then
    args+=(--rule-style visual_checklist_v3 --min-positive-support 6 --accept-gate always --fusion pool10_hard_rule --write-scope hard_only)
  else
    echo "Unknown mode: $mode"; exit 5
  fi
  if [[ "$phase" == evaluation ]]; then
    args+=(--threshold-file "$out/thresholds/${th_name}.json")
  fi

  env HIP_VISIBLE_DEVICES="$emb_dev" python scripts/run_rule_memory.py "${args[@]}"
  python scripts/audit_rule_memory.py "$dir/run" --count "$count" > "$dir/audit.json"
  if [[ "$phase" == calibration ]]; then
    python scripts/freeze_rule_threshold.py \
      --calibration "$dir/run" \
      --evaluation-inference "$splits/evaluation/inference.jsonl" \
      --output "$out/thresholds/${th_name}.json" > "$dir/threshold.log"
  fi
)

echo "=== PHASE 1: CALIBRATION (4 parallel: Cell3 & Cell4 x unan/hard) ==="
cal_specs=(
  "cal_cell3_unan:cell3:calibration:50:calibration:unanimous_pool10:cell3_unan:4:$p_3b0:$p_8b0"
  "cal_cell3_hard:cell3:calibration:50:calibration:hard_pool10:cell3_hard:5:$p_3b1:$p_8b0"
  "cal_cell4_unan:cell4:calibration:50:calibration:unanimous_pool10:cell4_unan:6:$p_3b0:$p_8b1"
  "cal_cell4_hard:cell4:calibration:50:calibration:hard_pool10:cell4_hard:7:$p_3b1:$p_8b1"
)
pids=(); names=()
for spec in "${cal_specs[@]}"; do
  IFS=':' read -r name cell split_sub count phase mode th_name emb_dev p3 p8 <<< "$spec"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; run_worker "$name" "$cell" "$split_sub" "$count" "$phase" "$mode" "$th_name" "$emb_dev" "$p3" "$p8"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "CAL FAILED: ${names[$i]}"; echo 1 > "$out/exit-code"; exit 1; }
  echo "${names[$i]} passed"
done

echo "=== PHASE 2: EVALUATION (4 parallel: Cell3 & Cell4 x unan_rec/hard_rec, N=100) ==="
eval_specs=(
  "eval_cell3_unan_rec:cell3:evaluation:100:evaluation:unanimous_pool10:cell3_unan:4:$p_3b0:$p_8b0"
  "eval_cell3_hard_rec:cell3:evaluation:100:evaluation:hard_pool10:cell3_hard:5:$p_3b1:$p_8b0"
  "eval_cell4_unan_rec:cell4:evaluation:100:evaluation:unanimous_pool10:cell4_unan:6:$p_3b0:$p_8b1"
  "eval_cell4_hard_rec:cell4:evaluation:100:evaluation:hard_pool10:cell4_hard:7:$p_3b1:$p_8b1"
)
pids=(); names=()
for spec in "${eval_specs[@]}"; do
  IFS=':' read -r name cell split_sub count phase mode th_name emb_dev p3 p8 <<< "$spec"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; run_worker "$name" "$cell" "$split_sub" "$count" "$phase" "$mode" "$th_name" "$emb_dev" "$p3" "$p8"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "${names[$i]} passed"
  else
    echo "EVAL FAILED: ${names[$i]}"
    status=1
  fi
done
echo "$status" > "$out/exit-code"
exit "$status"
