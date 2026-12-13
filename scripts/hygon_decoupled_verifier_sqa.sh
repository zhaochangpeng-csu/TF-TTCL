#!/usr/bin/env bash
# Causal Intervention: Decoupled Cross-Scale Verifier (Qwen2.5-VL-3B Solver + Qwen3-VL-8B Verifier)
# on ScienceQA Hard-Skill Continual (cal50 x 2 -> eval100 complete 2x2 matrix).
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
solver_dir="${MM_TTCL_SOLVER_DIR:-/data/cp-experiments/models/Qwen2.5-VL-3B-Instruct}"
solver_name="${MM_TTCL_SOLVER_NAME:-Qwen/Qwen2.5-VL-3B-Instruct}"
verifier_dir="${MM_TTCL_VERIFIER_DIR:-/data/cp-experiments/models/Qwen3-VL-8B-Instruct}"
verifier_name="${MM_TTCL_VERIFIER_NAME:-Qwen/Qwen3-VL-8B-Instruct}"
port_base="${MM_TTCL_PORT_BASE:-20710}"
max_model_len="${MM_TTCL_CONTEXT_LIMIT:-32768}"

project="$runroot/project"
out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
splits=/data/cp-experiments/mm-ttcl-continual-scienceqa-20261212
mkdir -p "$out" "$out/thresholds" "$out/services"
cd "$project"

export MM_TTCL_SOURCE_ID="base-decoupled-verifier-sqa-continual"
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

echo "=== STARTING 2x SOLVER (3B on HCU 0,1) + 2x VERIFIER (8B on HCU 2,3) ==="
p_s0=$((port_base+0)); p_s1=$((port_base+1))
p_v0=$((port_base+10)); p_v1=$((port_base+11))
start_vllm "solver0"   0 "$solver_dir"   "$solver_name"   "$p_s0"
start_vllm "solver1"   1 "$solver_dir"   "$solver_name"   "$p_s1"
start_vllm "verifier0" 2 "$verifier_dir" "$verifier_name" "$p_v0"
start_vllm "verifier1" 3 "$verifier_dir" "$verifier_name" "$p_v1"

wait_vllm "solver0"   "$p_s0" "${service_pids[0]}"
wait_vllm "solver1"   "$p_s1" "${service_pids[1]}"
wait_vllm "verifier0" "$p_v0" "${service_pids[2]}"
wait_vllm "verifier1" "$p_v1" "${service_pids[3]}"

run_worker() (
  set -euo pipefail
  name="$1"; split_sub="$2"; count="$3"; phase="$4"; mode="$5"; th_name="$6"; emb_dev="$7"; s_port="$8"; v_port="$9"
  dir="$out/$name"
  mkdir -p "$dir"
  args=(
    --inference "$splits/$split_sub/inference.jsonl" --images "$splits/$split_sub/images" --output "$dir/run"
    --dataset scienceqa_img --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B"
    --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$solver_dir"
    --vlm-name "$solver_name" --vlm-revision auto
    --verifier-url "http://127.0.0.1:$v_port/v1" --verifier-model "$verifier_dir"
    --verifier-name "$verifier_name" --verifier-revision auto
    --url "http://127.0.0.1:$s_port/v1" --count "$count" --store evidence --query image_text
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

echo "=== PHASE 1: CALIBRATION (2 parallel: 3B Solver + 8B Verifier) ==="
cal_specs=(
  "cal_unanimous_decoupled:calibration:50:calibration:unanimous_pool10:unanimous_decoupled:4:$p_s0:$p_v0"
  "cal_hard_decoupled:calibration:50:calibration:hard_pool10:hard_decoupled:5:$p_s1:$p_v1"
)
pids=(); names=()
for spec in "${cal_specs[@]}"; do
  IFS=':' read -r name split_sub count phase mode th_name emb_dev sp vp <<< "$spec"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; run_worker "$name" "$split_sub" "$count" "$phase" "$mode" "$th_name" "$emb_dev" "$sp" "$vp"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done
for i in "${!pids[@]}"; do
  wait "${pids[$i]}" || { echo "CAL FAILED: ${names[$i]}"; echo 1 > "$out/exit-code"; exit 1; }
  echo "${names[$i]} passed"
done

echo "=== PHASE 2: EVALUATION (4 parallel complete 2x2: 3B Solver + 8B Verifier) ==="
eval_specs=(
  "eval_unanimous_decoupled_recurrent:evaluation:100:evaluation:unanimous_pool10:unanimous_decoupled:4:$p_s0:$p_v0"
  "eval_unanimous_decoupled_shuffled:evaluation_shuffled:100:evaluation:unanimous_pool10:unanimous_decoupled:5:$p_s1:$p_v1"
  "eval_hard_decoupled_recurrent:evaluation:100:evaluation:hard_pool10:hard_decoupled:6:$p_s0:$p_v0"
  "eval_hard_decoupled_shuffled:evaluation_shuffled:100:evaluation:hard_pool10:hard_decoupled:7:$p_s1:$p_v1"
)
pids=(); names=()
for spec in "${eval_specs[@]}"; do
  IFS=':' read -r name split_sub count phase mode th_name emb_dev sp vp <<< "$spec"
  mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; run_worker "$name" "$split_sub" "$count" "$phase" "$mode" "$th_name" "$emb_dev" "$sp" "$vp"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi
done

echo "$status" > "$out/exit-code"
echo "ALL_COMPLETE=$status"
exit "$status"
