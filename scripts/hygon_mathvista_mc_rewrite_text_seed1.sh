#!/usr/bin/env bash
# Single 50-item, label-free MathVista MC text-only Tutor rewrite stream with seed=1
# (fresh independent directory; preserves the failed seed=0 run untouched).
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
project="$runroot/project"
out="$runroot/results"
data="${MM_TTCL_MATHVISTA_MC_INPUT:?}"
baseline="${MM_TTCL_MATHVISTA_MC_BASELINE_ROOT:?}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
deps=/data/cp-experiments/mm-ttcl-mathvista-20261210/deps
vlm_dev="${MM_TTCL_VLM_DEV:-0}"
emb_dev="${MM_TTCL_EMB_DEV:-1}"
port="${MM_TTCL_VLM_PORT:-19795}"

mkdir -p "$out/mathvista_mc_text"
cd "$project"

export PYTHONPATH="$deps:$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-mathvista-mc-rewrite
export MM_TTCL_CONTEXT_LIMIT=32768
export MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1

python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1

python - "$data" "$baseline/results/run" <<'PY'
import hashlib, json, sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels

d, base_run = map(Path, sys.argv[1:])
m = json.loads((d / 'manifest.json').read_text())
raw = (d / 'inference.jsonl').read_bytes()
if m['labels_read'] is not False or m['count'] != 50 or m['subset'] != '50 multiple-choice questions with 2-5 options disjoint from previous inputs':
    raise SystemExit('Invalid MathVista MC dev50 input')
if hashlib.sha256(raw).hexdigest() != m['inference_sha256']:
    raise SystemExit('Input hash mismatch')
for line in raw.splitlines():
    reject_labels(json.loads(line))

bm = json.loads((base_run / 'manifest.json').read_text())
if bm['labels_read'] is not False or bm['rewrite_mode'] != 'baseline' or bm['status'] != 'completed' or bm['processed'] != 50:
    raise SystemExit('Invalid baseline manifest')
if bm['input_sha256'] != m['inference_sha256'] or bm['ordered_ids'] != m['ordered_ids'] or [x[0] for x in bm['image_hashes']] != m['image_sha256']:
    raise SystemExit('Input does not match baseline')
PY

hy-smi > "$out/hcu-before.txt"
for device in "$vlm_dev" "$emb_dev"; do
  used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
  [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done

python - "$port" <<'PY'
import socket, sys
with socket.socket() as s:
    s.bind(('127.0.0.1', int(sys.argv[1])))
PY

dir="$out/mathvista_mc_text"
sampler_pid=''
service_pid=''
cleanup() {
  if [[ -n "$service_pid" ]]; then
    kill -- "-$service_pid" 2>/dev/null || true
    wait "$service_pid" 2>/dev/null || true
  fi
  if [[ -n "$sampler_pid" ]]; then
    kill "$sampler_pid" 2>/dev/null || true
    wait "$sampler_pid" 2>/dev/null || true
  fi
  hy-smi -d "$vlm_dev" --showmemuse > "$dir/hcu-vlm-after.txt" 2>&1 || true
  hy-smi -d "$emb_dev" --showmemuse > "$dir/hcu-emb-after.txt" 2>&1 || true
  hy-smi > "$out/hcu-after.txt" 2>&1 || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

(
  while true; do
    ts=$(date -Is)
    u0=$(hy-smi -d "$vlm_dev" --showmemuse 2>/dev/null | sed -n 's/.*memory use (%): //p' | head -n1)
    u1=$(hy-smi -d "$emb_dev" --showmemuse 2>/dev/null | sed -n 's/.*memory use (%): //p' | head -n1)
    echo "$ts hcu${vlm_dev}=${u0:-NA}% hcu${emb_dev}=${u1:-NA}%" >> "$out/hcu-samples.log"
    sleep 10
  done
) &
sampler_pid=$!

(
  set +e
  echo "START=$(date -Is)"
  (
    set -euo pipefail
    setsid env HIP_VISIBLE_DEVICES="$vlm_dev" VLLM_USE_FLASHINFER_SAMPLER=0 \
      vllm serve "$old/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
      --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 \
      --max-model-len "$MM_TTCL_CONTEXT_LIMIT" > "$dir/vllm.log" 2>&1 &
    spid=$!
    trap 'kill -- "-$spid" 2>/dev/null || true; wait "$spid" 2>/dev/null || true' EXIT
    ready=0
    for _ in $(seq 1 600); do
      kill -0 "$spid" 2>/dev/null || { echo 'vLLM exited'; exit 3; }
      if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null; then
        ready=1; break
      fi
      sleep 2
    done
    [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout'; exit 4; }

    env HIP_VISIBLE_DEVICES="$emb_dev" python - "$data/inference.jsonl" "$data/images" "$dir/run" "$old/embedding" "http://127.0.0.1:$port/v1" <<'PYRUN'
import hashlib, sys
from pathlib import Path
from core.multimodal.client import OpenAIVLMClient
from core.multimodal.tf_ttcl_direct_runner import DirectRunner
from core.multimodal.tf_ttcl_text_embedding import Qwen3TextEmbedder
from scripts.run_mm_direct import load_samples

inference, images, output, embedding, url = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
samples = load_samples(inference, images, 'mathvista_mc', 50)
source_hash = hashlib.sha256(inference.read_bytes()).hexdigest()
model = 'Qwen/Qwen2.5-VL-7B-Instruct'
backend = OpenAIVLMClient(url, model)
if model not in [x.id for x in backend.client.models.list().data]:
    raise ValueError('Expected frozen VLM is not served')
embedding_sha = hashlib.sha256((embedding / 'model.safetensors').read_bytes()).hexdigest()
embedder = Qwen3TextEmbedder(str(embedding), device='cuda')
DirectRunner(
    backend,
    embedder,
    samples,
    output,
    source_hash,
    'cc594898137f460bfe9f0759e9844b3ce807cfb5',
    embedding_sha,
    seed=1,
    rewrite_mode='text',
    open_partition='top_half',
).run()
PYRUN
    kill -- "-$spid" 2>/dev/null || true
    wait "$spid" 2>/dev/null || true
    trap - EXIT
    python scripts/audit_mathvista_mc_rewrite.py "$dir/run" --count 50 --expected-mode text > "$dir/audit.json"
  )
  rc=$?
  echo "END=$(date -Is)"
  echo "EXIT_CODE=$rc"
  echo "$rc" > "$dir/exit-code"
  exit "$rc"
) > "$dir/worker.log" 2>&1
status=$?
echo "$status" > "$out/exit-code"
if [[ "$status" == 0 ]]; then
  echo "mathvista_mc_text (seed=1) passed"
else
  echo "mathvista_mc_text (seed=1) failed"
fi
exit "$status"
