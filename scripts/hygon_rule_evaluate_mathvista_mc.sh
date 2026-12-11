#!/usr/bin/env bash
# Seven independent 50-item MathVista MC label-free evaluation streams:
# Batch 1: 4 frozen-threshold rule streams; Batch 2: direct baseline + threshold/verifier ablations.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
project="$runroot/project"
out="$runroot/results"
splits="${MM_TTCL_MATHVISTA_MC_RULE_SPLITS:?}"
cal="${MM_TTCL_RULE_CALIBRATION_ROOT:?}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
mkdir -p "$out"
cd "$project"

export MM_TTCL_SOURCE_ID=base-4e9465b-rule-memory-mathvista-mc
export MM_TTCL_CONTEXT_LIMIT=32768
export MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$deps:$project"

[[ "$(cat "$cal/results/exit-code")" == 0 ]]
mkdir -p "$out/thresholds"
for item in text_text text_image_text evidence_text evidence_image_text; do
  [[ -s "$cal/results/thresholds/mathvista_mc_${item}.json" ]] || { echo "missing frozen threshold: $item"; exit 2; }
  cp "$cal/results/thresholds/mathvista_mc_${item}.json" "$out/thresholds/mathvista_mc_${item}.json"
done

python - "$splits" "$out/thresholds" <<'PYGATE'
import hashlib, json, sys
from pathlib import Path
from core.multimodal.rule_memory import load_frozen_threshold
from scripts.run_mm_direct import reject_labels

root, thresholds = map(Path, sys.argv[1:])
m = json.loads((root / 'manifest.json').read_text())
a, b = m['splits']['calibration'], m['splits']['evaluation']
if m['labels_read'] is not False or m['answer_values_extracted'] is not False or a['count'] != 50 or b['count'] != 50:
    raise SystemExit('Invalid data isolation')
for key in ('ids', 'image_sha256'):
    if set(a[key]) & set(b[key]):
        raise SystemExit('Split overlap: ' + key)
raw = (root / 'evaluation/inference.jsonl').read_bytes()
if hashlib.sha256(raw).hexdigest() != b['inference_sha256']:
    raise SystemExit('Evaluation input changed')
rows = [json.loads(line) for line in raw.splitlines()]
for row in rows:
    reject_labels(row)
ids = ['mathvista_mc:' + str(row['id']) for row in rows]
for file in thresholds.glob('*.json'):
    threshold = load_frozen_threshold(file)
    threshold.require_disjoint(ids)
    if set(threshold.development_ids) != {'mathvista_mc:' + str(qid) for qid in a['ids']}:
        raise SystemExit('Threshold development split mismatch')
PYGATE

sha256sum "$out"/thresholds/*.json > "$out/thresholds-sha256.txt"
sha256sum -c "$assets/model-sha256.txt" > "$out/rule-model-sha-check.log"
sha256sum "$assets/model-sha256.txt" > "$out/rule-model-manifest-sha256.txt"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1

hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5 6 7; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done

python - <<'PY'
import socket
for port in range(19830, 19834):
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
  store="$1"; query="$2"; device="$3"; port="$4"; name="${5:-mathvista_mc_${store}_${query}}"; ablation="${6:-none}"
  dir="$out/$name"
  mkdir -p "$dir"
  service_pid=''
  extra=()
  if [[ "$ablation" == threshold ]]; then extra+=(--disable-threshold)
  elif [[ "$ablation" == verifier ]]; then extra+=(--disable-verifier)
  elif [[ "$ablation" != none ]]; then echo 'Invalid ablation'; exit 2
  fi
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
    if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then
      ready=1; break
    fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }

  env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
    --inference "$splits/evaluation/inference.jsonl" --images "$splits/evaluation/images" --output "$dir/run" --dataset mathvista_mc \
    --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" --official-code "$assets/Qwen3-VL-Embedding-repo" \
    --vlm-model "$old/modelscope_test" --url "http://127.0.0.1:$port/v1" --count 50 --store "$store" --query "$query" \
    --phase evaluation --threshold-file "$out/thresholds/mathvista_mc_${store}_${query}.json" "${extra[@]}"

  cleanup
  service_pid=''
  python scripts/audit_rule_memory.py "$dir/run" --count 50 > "$dir/audit.json"
)

pids=(); names=()
for item in text:text text:image_text evidence:text evidence:image_text; do
  store="${item%:*}"; query="${item#*:}"; i=${#pids[@]}; name="mathvista_mc_${store}_${query}"; mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; worker "$store" "$query" "$i" "$((19830+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi
done
hy-smi > "$out/rule-streams-hcu-after.txt" 2>&1 || true

worker_baseline() (
  set -euo pipefail
  dir="$out/mathvista_mc_baseline"
  mkdir -p "$dir"
  service_pid=''
  cleanup() {
    if [[ -n "$service_pid" ]]; then
      kill -- "-$service_pid" 2>/dev/null || true
      wait "$service_pid" 2>/dev/null || true
    fi
    hy-smi -d 0 --showmemuse > "$dir/vlm-hcu-after.txt" 2>&1 || true
    hy-smi -d 4 --showmemuse > "$dir/embedding-hcu-after.txt" 2>&1 || true
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  for device in 0 4; do
    used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
    [[ "$used" == 0 ]] || exit 2
  done
  setsid env HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" \
    --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port 19830 --trust-remote-code \
    --gpu-memory-utilization 0.75 --max-model-len 32768 > "$dir/vllm.log" 2>&1 &
  service_pid=$!
  ready=0
  for _ in $(seq 1 600); do
    kill -0 "$service_pid" 2>/dev/null || exit 3
    if curl --silent --max-time 2 --fail http://127.0.0.1:19830/health >/dev/null; then ready=1; break; fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || exit 4

  env HIP_VISIBLE_DEVICES=4 python scripts/run_mm_direct.py --inference "$splits/evaluation/inference.jsonl" \
    --images "$splits/evaluation/images" --output "$dir/run" --dataset mathvista_mc --embedding "$old/embedding" \
    --embedding-device cuda --count 50 --url http://127.0.0.1:19830/v1

  cleanup
  service_pid=''
  python scripts/audit_mathvista_mc.py "$dir/run" --count 50 > "$dir/audit.json"
)

mkdir -p "$out/mathvista_mc_baseline"
(set +e; echo "START=$(date -Is)"; worker_baseline; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/mathvista_mc_baseline/exit-code"; exit "$rc") > "$out/mathvista_mc_baseline/worker.log" 2>&1 &
pids=("$!"); names=(mathvista_mc_baseline)
for mode in threshold verifier; do
  i=${#pids[@]}; name="mathvista_mc_ablate_${mode}"; mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; worker text image_text "$i" "$((19830+i))" "$name" "$mode"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done

for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi
done

stop_sampler
sampler_pid=''
hy-smi > "$out/hcu-after.txt" 2>&1 || true
echo "$status" > "$out/exit-code"
if [[ "$status" == 0 ]]; then
  echo 'All seven MathVista MC evaluation streams completed label-free predictions and audits.'
fi
exit "$status"
