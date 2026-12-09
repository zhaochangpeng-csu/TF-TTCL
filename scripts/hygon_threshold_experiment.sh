#!/usr/bin/env bash
# Independent online streams; inference and auditing never read labels.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}"
count="${MM_TTCL_COUNT:?}"
[[ "$count" == 20 || "$count" == 50 ]] || { echo 'Count must be 20 or 50'; exit 2; }
old=/data/cp-experiments/tf-ttcl-hygon-20261124
project="$runroot/project"; out="$runroot/results"
mkdir -p "$out"; cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-threshold-module MM_TTCL_CONTEXT_LIMIT=32768
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
if [[ "$count" == 50 ]]; then
  smoke="${MM_TTCL_SMOKE_ROOT:?}"
  [[ "$(cat "$smoke/results/exit-code")" == 0 ]]
  for name in scienceqa_img_cosine_0_5 textvqa_top_half textvqa_cosine_0_5; do
    [[ "$(cat "$smoke/results/$name/exit-code")" == 0 ]]
    python scripts/audit_mm_smoke.py "$smoke/results/$name/run" --count 20 > "$out/$name-smoke-audit.json"
  done
  python - "$smoke" "$project" <<'PY'
import hashlib,json,sys
from pathlib import Path
s,p=map(Path,sys.argv[1:])
def fingerprint(root):
 files=sorted((root/'core/multimodal').glob('*.py'))
 files+=sorted((root/'core/source/prompts').rglob('*.md'))
 files += [root/'scripts/run_mm_direct.py']
 return [(str(f.relative_to(root)),hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
if fingerprint(s/'project') != fingerprint(p): raise SystemExit('Smoke inference source differs')
for name in ('scienceqa_img_cosine_0_5','textvqa_top_half','textvqa_cosine_0_5'):
 m=json.loads((s/'results'/name/'run/manifest.json').read_text())
 expected_device={'scienceqa_img_cosine_0_5':'3','textvqa_top_half':'4','textvqa_cosine_0_5':'5'}[name]
 if m['embedding_device']!='cuda' or m['embedding_cpu_threads']!=4 or m['embedding_visible_devices']!=expected_device or m['context_limit']!=32768: raise SystemExit('Smoke config mismatch: '+name)
PY
fi
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5; do
 used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
 [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%"; exit 2; }
done
python - <<'PY'
import socket
for port in range(19610,19613):
 with socket.socket() as s: s.bind(('127.0.0.1',port))
PY
worker() (
 set -euo pipefail
 dataset="$1"; partition="$2"; device="$3"; port="$4"
 dir="$out/${dataset}_${partition}"; mkdir -p "$dir"
 service_pid=''
 cleanup() {
  if [[ -n "$service_pid" ]]; then kill -- "-$service_pid" 2>/dev/null || true; wait "$service_pid" 2>/dev/null || true; fi
  hy-smi -d "$device" --showmemuse > "$dir/hcu-after.txt" 2>&1 || true
  hy-smi -d "$((device+3))" --showmemuse > "$dir/embedding-hcu-after.txt" 2>&1 || true
 }
 trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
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
  data="$old/project/data/multimodal/scienceqa_modelscope_train"; inference="$data/dev400_tf_ttcl_mm_direct.inference.jsonl"
 else
  data="$old/project/data/multimodal/textvqa_train_tf_ttcl_mm_direct"; inference="$data/inference.jsonl"
 fi
 env HIP_VISIBLE_DEVICES="$((device+3))" python scripts/run_mm_direct.py --embedding-device cuda --inference "$inference" --images "$data/images" \
  --output "$dir/run" --dataset "$dataset" --rewrite-mode baseline --open-partition "$partition" \
  --embedding "$old/embedding" --count "$count" --url "http://127.0.0.1:$port/v1"
 cleanup; service_pid=''
 python scripts/audit_mm_smoke.py "$dir/run" --count "$count" > "$dir/audit.json"
)
pids=(); names=()
for item in scienceqa_img:cosine_0_5 textvqa:top_half textvqa:cosine_0_5; do
 dataset="${item%:*}"; partition="${item#*:}"; i=${#pids[@]}; dir="$out/${dataset}_${partition}"; mkdir -p "$dir"
 (set +e; echo "START=$(date -Is)"; worker "$dataset" "$partition" "$i" "$((19610+i))"; rc=$?; echo "END=$(date -Is)"; echo "EXIT_CODE=$rc"; echo "$rc" > "$dir/exit-code"; exit "$rc") > "$dir/worker.log" 2>&1 &
 pids+=("$!"); names+=("${dataset}_${partition}")
done
status=0
for i in "${!pids[@]}"; do if wait "${pids[$i]}"; then echo "${names[$i]} passed"; else echo "${names[$i]} failed"; status=1; fi; done
hy-smi > "$out/hcu-after.txt" 2>&1 || true
exit "$status"
