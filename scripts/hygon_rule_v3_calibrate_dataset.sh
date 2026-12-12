#!/usr/bin/env bash
# Parameterized 4-stream calibration for contrastive_v2 + Top-2 cap + method_transfer_v2 + decoupled evidence.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
dataset="${MM_TTCL_DATASET:?}"
splits="${MM_TTCL_SPLITS_ROOT:?}"
port_base="${MM_TTCL_PORT_BASE:-19900}"
rewrite_mode="${MM_TTCL_REWRITE_MODE:-baseline}"
open_partition="${MM_TTCL_OPEN_PARTITION:-top_half}"
evidence_inj="${MM_TTCL_EVIDENCE_INJECTION:-text_only}"
min_support="${MM_TTCL_MIN_POSITIVE_SUPPORT:-1}"
inject_gate="${MM_TTCL_INJECT_GATE:-always}"
count="${MM_TTCL_COUNT:-50}"

project="$runroot/project"
out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
mkdir -p "$out"
cd "$project"

export MM_TTCL_SOURCE_ID="base-4e9465b-rule-memory-v3-${dataset}"
export MM_TTCL_CONTEXT_LIMIT=32768
export MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$deps:$project"

python - "$splits" "$count" <<'PY'
import hashlib, json, sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels

sp, cnt = Path(sys.argv[1]), int(sys.argv[2])
m = json.loads((sp / 'manifest.json').read_text())
if m.get('labels_read') is True or m.get('answer_values_extracted') is True:
    raise SystemExit('Data labels were extracted')
a, b = m['splits']['calibration'], m['splits']['evaluation']
if a['count'] != cnt or b['count'] != cnt:
    raise SystemExit(f'Expected {cnt} items per split')
for key in ('ids', 'image_sha256'):
    if set(a[key]) & set(b[key]):
        raise SystemExit('Split overlap: ' + key)
if 'image_ids' in a and 'image_ids' in b and (set(a['image_ids']) & set(b['image_ids'])):
    raise SystemExit('Split overlap: image_ids')
for name in ('calibration', 'evaluation'):
    raw = (sp / name / 'inference.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != m['splits'][name]['inference_sha256']:
        raise SystemExit('Split input changed')
    for line in raw.splitlines():
        reject_labels(json.loads(line))
PY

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
  store="$1"; query="$2"; device="$3"; port="$4"
  name="${dataset}_${store}_${query}"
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

  extra=(--verifier-style method_transfer_v2 --rule-style contrastive_v2 --max-injected-per-kind 1
         --min-positive-support "$min_support" --inject-gate "$inject_gate")
  if [[ "$store" == evidence ]]; then
    extra+=(--evidence-injection "$evidence_inj")
  fi

  env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
    --inference "$splits/calibration/inference.jsonl" --images "$splits/calibration/images" --output "$dir/run" --dataset "$dataset" \
    --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
    --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
    --url "http://127.0.0.1:$port/v1" --count "$count" --store "$store" --query "$query" --phase calibration \
    --rewrite-mode "$rewrite_mode" --open-partition "$open_partition" "${extra[@]}"

  cleanup
  service_pid=''
  python scripts/audit_rule_memory.py "$dir/run" --count "$count" > "$dir/audit.json"
)

pids=(); names=()
for item in text:text text:image_text evidence:text evidence:image_text; do
  store="${item%:*}"; query="${item#*:}"; i=${#pids[@]}; name="${dataset}_${store}_${query}"; mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; worker "$store" "$query" "$i" "$((port_base+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
  pids+=("$!"); names+=("$name")
done

status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi
done

stop_sampler
sampler_pid=''
hy-smi > "$out/hcu-after.txt" 2>&1 || true
if [[ "$status" != 0 ]]; then
  echo "$status" > "$out/exit-code"
  exit "$status"
fi

mkdir -p "$out/thresholds"
for name in "${names[@]}"; do
  python scripts/freeze_rule_threshold.py --calibration "$out/$name/run" \
    --evaluation-inference "$splits/evaluation/inference.jsonl" \
    --output "$out/thresholds/$name.json" > "$out/thresholds/$name.log"
done
echo 0 > "$out/exit-code"
echo "All four ${dataset} v3 development-only thresholds frozen; no labels read."
