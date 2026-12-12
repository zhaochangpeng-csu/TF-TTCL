#!/usr/bin/env bash
# Evaluate 4 parallel streams on fresh heldout100: baseline, No-ACG (v3), ACG-Lite, ACG-Full!
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
dataset="${MM_TTCL_DATASET:?}"
splits="${MM_TTCL_SPLITS_ROOT:?}"
cal="${MM_TTCL_V5_CALIBRATION_ROOT:?}"
open_partition="${MM_TTCL_OPEN_PARTITION:-top_half}"
port_base="${MM_TTCL_PORT_BASE:-20020}"

project="$runroot/project"
out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
mkdir -p "$out"
cd "$project"

export MM_TTCL_SOURCE_ID="base-4e9465b-heldout100-v5-${dataset}"
export MM_TTCL_CONTEXT_LIMIT=32768
export MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$deps:$project"

[[ "$(cat "$cal/results/exit-code")" == 0 ]]
mkdir -p "$out/thresholds"
for tag in no_acg acg_lite acg_full; do
  name="${dataset}_${tag}"
  [[ -s "$cal/results/thresholds/${name}.json" ]] || { echo "missing frozen threshold: $name"; exit 2; }
  cp "$cal/results/thresholds/${name}.json" "$out/thresholds/${name}.json"
done

python - "$splits" "$out/thresholds" "$dataset" <<'PYGATE'
import hashlib, json, sys
from pathlib import Path
from core.multimodal.rule_memory import load_frozen_threshold
from scripts.run_mm_direct import reject_labels

root, thresholds, dataset = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
m = json.loads((root / 'manifest.json').read_text())
a, b = m['splits']['calibration'], m['splits']['evaluation']
if m.get('labels_read') is True or m.get('answer_values_extracted') is True or a['count'] != 50 or b['count'] != 100:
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
ids = [f'{dataset}:' + str(row['id']) for row in rows]
for file in thresholds.glob('*.json'):
    threshold = load_frozen_threshold(file)
    threshold.require_disjoint(ids)
    if set(threshold.development_ids) != {f'{dataset}:' + str(qid) for qid in a['ids']}:
        raise SystemExit('Threshold development split mismatch')
PYGATE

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
  tag="$1"; rw="$2"; min_sup="$3"; inj_gate="$4"; acc_gate="$5"; device="$6"; port="$7"
  name="${dataset}_${tag}"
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

  if [[ "$tag" == baseline ]]; then
    env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_mm_direct.py \
      --inference "$splits/evaluation/inference.jsonl" --images "$splits/evaluation/images" --output "$dir/run" \
      --dataset "$dataset" --embedding "$old/embedding" --url "http://127.0.0.1:$port/v1" --count 100 \
      --embedding-device cuda --rewrite-mode baseline --open-partition top_half
    cleanup
    service_pid=''
    if [[ "$dataset" == mathvista_mc ]]; then
      python scripts/audit_mathvista_mc.py "$dir/run" --count 100 > "$dir/audit.json"
    else
      python scripts/audit_mm_smoke.py "$dir/run" --count 100 > "$dir/audit.json"
    fi
  else
    env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
      --inference "$splits/evaluation/inference.jsonl" --images "$splits/evaluation/images" --output "$dir/run" --dataset "$dataset" \
      --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
      --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
      --url "http://127.0.0.1:$port/v1" --count 100 --store evidence --query image_text --phase evaluation \
      --threshold-file "$out/thresholds/${name}.json" \
      --rewrite-mode "$rw" --open-partition "$open_partition" \
      --rule-style contrastive_v2 --max-injected-per-kind 1 \
      --verifier-style method_transfer_v2 --evidence-injection text_only \
      --min-positive-support "$min_sup" --inject-gate "$inj_gate" --accept-gate "$acc_gate"
    cleanup
    service_pid=''
    python scripts/audit_rule_memory.py "$dir/run" --count 100 > "$dir/audit.json"
  fi
)

pids=(); names=()
specs=(
  "baseline:baseline:1:always:always"
  "no_acg:baseline:1:always:always"
  "acg_lite:none:3:disagreement:monotonic"
  "acg_full:text:3:disagreement:monotonic"
)
for i in "${!specs[@]}"; do
  IFS=':' read -r tag rw min_sup inj_gate acc_gate <<< "${specs[$i]}"
  name="${dataset}_${tag}"; mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; worker "$tag" "$rw" "$min_sup" "$inj_gate" "$acc_gate" "$i" "$((port_base+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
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
if [[ "$status" == 0 ]]; then
  echo "All four ${dataset} heldout100 evaluation streams completed label-free predictions and audits."
fi
exit "$status"
