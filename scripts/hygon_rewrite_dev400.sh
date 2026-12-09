#!/usr/bin/env bash
# Six independent exploratory 400-sample online streams; never read labels.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?set independent run root}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
project="$runroot/project"
smoke="${MM_TTCL_SMOKE_ROOT:?set completed smoke root}"
baseline="${MM_TTCL_BASELINE_ROOT:?set completed baseline root}"
out="$runroot/results"
mkdir -p "$out"
cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-rewrite-module
export MM_TTCL_CONTEXT_LIMIT=32768
[[ "$(cat "$smoke/results/exit-code")" == 0 ]]
for dataset in scienceqa_img textvqa; do
  for mode in text image both; do
    prior="$smoke/results/${dataset}_${mode}"
    [[ "$(cat "$prior/exit-code")" == 0 ]]
    python scripts/audit_mm_smoke.py "$prior/run" --count 20 > "$out/${dataset}_${mode}-smoke-audit.json"
  done
done
python - "$smoke/results" "$baseline" <<'PYGATE'
import json, sys
from pathlib import Path
smoke, baseline = map(Path, sys.argv[1:])
fields=('input_sha256','model','model_revision','embedding_revision','prompt_sha256','context_limit','seed','candidate_max_tokens','tutor_max_tokens','rule_max_tokens','rule_top_k_each','teacher_temperature','student_temperature','student_top_p')
for dataset in ('scienceqa_img','textvqa'):
    b=json.loads((baseline/('scienceqa' if dataset=='scienceqa_img' else dataset)/'manifest.json').read_text())
    if len(b['ordered_ids']) != 400 or b.get('labels_read') is not False: raise SystemExit('Incomplete or label-contaminated baseline')
    for mode in ('text','image','both'):
        a=json.loads((smoke/f'{dataset}_{mode}'/'run'/'manifest.json').read_text())
        for field in fields:
            if a.get(field) != b.get(field): raise SystemExit(f'{dataset} {mode}: baseline mismatch {field}')
        if a['ordered_ids'] != b['ordered_ids'][:20] or a['image_hashes'] != b['image_hashes'][:20]: raise SystemExit('Baseline sample prefix mismatch')
        if a['rewrite_mode'] != mode or a.get('labels_read') is not False: raise SystemExit('Invalid smoke mode or label isolation')
print('Smoke and exploratory baseline gates passed')
PYGATE
python -m unittest discover -s tests -v > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done
python - <<'PY'
import socket
for port in range(19540,19546):
 with socket.socket() as s: s.bind(('127.0.0.1',port))
PY
worker() (
  set -euo pipefail
  dataset="$1"; mode="$2"; device="$3"; port="$4"
  dir="$out/${dataset}_${mode}"; mkdir -p "$dir"
  service_pid=''
  cleanup() {
    if [[ -n "$service_pid" ]]; then kill -- "-$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true; fi
    hy-smi -d "$device" --showmemuse > "$dir/hcu-after.txt" 2>&1 || true
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  setsid env HIP_VISIBLE_DEVICES="$device" VLLM_USE_FLASHINFER_SAMPLER=0 \
    vllm serve "$old/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
    --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 \
    --max-model-len "$MM_TTCL_CONTEXT_LIMIT" > "$dir/vllm.log" 2>&1 &
  service_pid=$!
  ready=0
  for _ in $(seq 1 600); do
    kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
    if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }
  if [[ "$dataset" == scienceqa_img ]]; then
    data="$old/project/data/multimodal/scienceqa_modelscope_train"
    inference="$data/dev400_tf_ttcl_mm_direct.inference.jsonl"
  else
    data="$old/project/data/multimodal/textvqa_train_tf_ttcl_mm_direct"
    inference="$data/inference.jsonl"
  fi
  python scripts/run_mm_direct.py --inference "$inference" --images "$data/images" \
    --output "$dir/run" --dataset "$dataset" --rewrite-mode "$mode" \
    --embedding "$old/embedding" --count 400 --url "http://127.0.0.1:$port/v1"
  cleanup; service_pid=''
  python scripts/audit_mm_smoke.py "$dir/run" --count 400 > "$dir/audit.json"
  python scripts/summarize_rewrite_smoke.py "$dir/run" 400 > "$dir/rewrite-summary.json"
)
pids=(); names=()
for dataset in scienceqa_img textvqa; do
  for mode in text image both; do
    i=${#pids[@]}; port=$((19540+i)); dir="$out/${dataset}_${mode}"; mkdir -p "$dir"
    (set +e; echo "START=$(date -Is)"; worker "$dataset" "$mode" "$i" "$port"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$dir/exit-code"; exit "$rc") > "$dir/worker.log" 2>&1 &
    pids+=("$!"); names+=("${dataset}_${mode}")
  done
done
status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi
done
hy-smi > "$out/hcu-after.txt" 2>&1 || true
exit "$status"
