#!/usr/bin/env bash
# Four independent 50-item MathVista MC rule calibration streams; thresholds fit dev VLM judgments only.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
project="$runroot/project"
out="$runroot/results"
splits="${MM_TTCL_MATHVISTA_MC_RULE_SPLITS:?}"
smoke="${MM_TTCL_RULE_SMOKE_ROOT:?}"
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

[[ "$(cat "$smoke/results/exit-code")" == 0 ]]
for item in text_text text_image_text evidence_text evidence_image_text; do
  [[ "$(cat "$smoke/results/mathvista_mc_${item}/exit-code")" == 0 ]]
  python scripts/audit_rule_memory.py "$smoke/results/mathvista_mc_${item}/run" --count 20 > "$out/prior-smoke-${item}-audit.json"
done

python - "$smoke/project" "$project" "$splits" <<'PY'
import hashlib, json, sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels

s, p, sp = map(Path, sys.argv[1:])
def fp(root):
    files = sorted((root / 'core/multimodal').glob('*.py')) + sorted((root / 'core/source/prompts').rglob('*.md')) + [root / 'scripts/run_mm_direct.py', root / 'scripts/run_rule_memory.py']
    return [(str(f.relative_to(root)), hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
if fp(s) != fp(p):
    raise SystemExit('Inference source differs from smoke')

m = json.loads((sp / 'manifest.json').read_text())
if m['labels_read'] is not False or m['answer_values_extracted'] is not False:
    raise SystemExit('Data labels were extracted')
a, b = m['splits']['calibration'], m['splits']['evaluation']
if a['count'] != 50 or b['count'] != 50:
    raise SystemExit('Need 50 items per split')
for key in ('ids', 'image_sha256'):
    if set(a[key]) & set(b[key]):
        raise SystemExit('Split overlap: ' + key)
for name in ('calibration', 'evaluation'):
    raw = (sp / name / 'inference.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest() != m['splits'][name]['inference_sha256']:
        raise SystemExit('Split input changed')
    for line in raw.splitlines():
        reject_labels(json.loads(line))
PY

sha256sum -c "$assets/model-sha256.txt" > "$out/rule-model-sha-check.log"
sha256sum "$assets/model-sha256.txt" > "$out/rule-model-manifest-sha256.txt"
sha256sum "$assets/Qwen3-VL-Embedding-repo/src/models/qwen3_vl_embedding.py" > "$out/official-code-sha256.txt"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1

hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5 6 7; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done

python - <<'PY'
import socket
for port in range(19820, 19824):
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
  dir="$out/mathvista_mc_${store}_${query}"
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
    if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then
      ready=1; break
    fi
    sleep 2
  done
  [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }

  env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
    --inference "$splits/calibration/inference.jsonl" --images "$splits/calibration/images" --output "$dir/run" --dataset mathvista_mc \
    --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
    --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
    --url "http://127.0.0.1:$port/v1" --count 50 --store "$store" --query "$query" --phase calibration

  cleanup
  service_pid=''
  python scripts/audit_rule_memory.py "$dir/run" --count 50 > "$dir/audit.json"
)

pids=(); names=()
for item in text:text text:image_text evidence:text evidence:image_text; do
  store="${item%:*}"; query="${item#*:}"; i=${#pids[@]}; name="mathvista_mc_${store}_${query}"; mkdir -p "$out/$name"
  (set +e; echo "START=$(date -Is)"; worker "$store" "$query" "$i" "$((19820+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$out/$name/exit-code"; exit "$rc") > "$out/$name/worker.log" 2>&1 &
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
echo 'All four MathVista MC development-only thresholds frozen against VLM applicability judgments; no labels read.'
