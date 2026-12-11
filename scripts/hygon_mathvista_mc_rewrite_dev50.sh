#!/usr/bin/env bash
# Three independent 50-item, label-free MathVista MC Tutor rewrite streams (text, image, both)
# paired against the completed 50-item direct-transfer baseline.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
project="$runroot/project"
out="$runroot/results"
data="${MM_TTCL_MATHVISTA_MC_INPUT:?}"
smoke="${MM_TTCL_MATHVISTA_MC_REWRITE_SMOKE_ROOT:?}"
baseline="${MM_TTCL_MATHVISTA_MC_BASELINE_ROOT:?}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
mkdir -p "$out"
cd "$project"

export PYTHONPATH="$deps:$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-mathvista-mc-rewrite
export MM_TTCL_CONTEXT_LIMIT=32768
export MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1

python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1

[[ "$(cat "$smoke/results/exit-code")" == 0 ]]
[[ "$(cat "$baseline/results/exit-code")" == 0 ]]
for mode in text image both; do
  [[ "$(cat "$smoke/results/mathvista_mc_${mode}/exit-code")" == 0 ]]
  python scripts/audit_mathvista_mc_rewrite.py "$smoke/results/mathvista_mc_${mode}/run" --count 20 --expected-mode "$mode" > "$out/prior-smoke-${mode}-audit.json"
done

python - "$smoke/project" "$project" "$data" "$smoke/input_link" "$baseline/results/run" <<'PY'
import hashlib, json, sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels

s, p, d, smoke_in, base_run = map(Path, sys.argv[1:])

def fp(root):
    files = sorted((root / 'core/multimodal').glob('*.py')) + sorted((root / 'core/source/prompts').rglob('*.md')) + [root / 'scripts/run_mm_direct.py']
    return [(str(f.relative_to(root)), hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]

if fp(s) != fp(p):
    raise SystemExit('Inference source differs from smoke')

m = json.loads((d / 'manifest.json').read_text())
raw = (d / 'inference.jsonl').read_bytes()
if m['labels_read'] is not False or m['count'] != 50 or m['subset'] != '50 multiple-choice questions with 2-5 options disjoint from previous inputs':
    raise SystemExit('Invalid MathVista MC dev50 input')
if hashlib.sha256(raw).hexdigest() != m['inference_sha256']:
    raise SystemExit('Dev50 input hash mismatch')
for line in raw.splitlines():
    reject_labels(json.loads(line))

sm = json.loads((smoke_in / 'manifest.json').read_text())
if set(m['ordered_ids']) & set(sm['ordered_ids']) or set(m['image_sha256']) & set(sm['image_sha256']):
    raise SystemExit('Dev50 overlaps smoke')

bm = json.loads((base_run / 'manifest.json').read_text())
if bm['labels_read'] is not False or bm['rewrite_mode'] != 'baseline' or bm['status'] != 'completed' or bm['processed'] != 50:
    raise SystemExit('Invalid baseline manifest')
if bm['input_sha256'] != m['inference_sha256'] or bm['ordered_ids'] != m['ordered_ids'] or [x[0] for x in bm['image_hashes']] != m['image_sha256']:
    raise SystemExit('Dev50 input does not match baseline')
PY

hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done

python - <<'PY'
import socket
for port in (19790, 19791, 19792):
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
    for d in 0 1 2 3 4 5; do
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
  mode="$1"; vlm_dev="$2"; emb_dev="$3"; port="$4"
  dir="$out/mathvista_mc_${mode}"
  mkdir -p "$dir"
  service_pid=''
  cleanup() {
    if [[ -n "$service_pid" ]]; then
      kill -- "-$service_pid" 2>/dev/null || true
      wait "$service_pid" 2>/dev/null || true
    fi
    hy-smi -d "$vlm_dev" --showmemuse > "$dir/hcu-vlm-after.txt" 2>&1 || true
    hy-smi -d "$emb_dev" --showmemuse > "$dir/hcu-emb-after.txt" 2>&1 || true
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM

  setsid env HIP_VISIBLE_DEVICES="$vlm_dev" VLLM_USE_FLASHINFER_SAMPLER=0 \
    vllm serve "$old/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
    --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 \
    --max-model-len "$MM_TTCL_CONTEXT_LIMIT" > "$dir/vllm.log" 2>&1 &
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

  env HIP_VISIBLE_DEVICES="$emb_dev" python scripts/run_mm_direct.py \
    --inference "$data/inference.jsonl" --images "$data/images" \
    --output "$dir/run" --dataset mathvista_mc --rewrite-mode "$mode" \
    --embedding "$old/embedding" --embedding-device cuda --count 50 \
    --url "http://127.0.0.1:$port/v1"

  cleanup
  service_pid=''
  python scripts/audit_mathvista_mc_rewrite.py "$dir/run" --count 50 --expected-mode "$mode" > "$dir/audit.json"
)

modes=(text image both)
vlm_devs=(0 1 2)
emb_devs=(3 4 5)
ports=(19790 19791 19792)
pids=()

for i in 0 1 2; do
  mode="${modes[$i]}"; dir="$out/mathvista_mc_${mode}"; mkdir -p "$dir"
  (
    set +e
    echo "START=$(date -Is)"
    worker "$mode" "${vlm_devs[$i]}" "${emb_devs[$i]}" "${ports[$i]}"
    rc=$?
    echo "END=$(date -Is)"
    echo "EXIT_CODE=$rc"
    echo "$rc" > "$dir/exit-code"
    exit "$rc"
  ) > "$dir/worker.log" 2>&1 &
  pids+=("$!")
done

status=0
for i in 0 1 2; do
  if wait "${pids[$i]}"; then
    echo "mathvista_mc_${modes[$i]} passed"
  else
    echo "mathvista_mc_${modes[$i]} failed"
    status=1
  fi
done

stop_sampler
sampler_pid=''
hy-smi > "$out/hcu-after.txt" 2>&1 || true
echo "$status" > "$out/exit-code"
exit "$status"
