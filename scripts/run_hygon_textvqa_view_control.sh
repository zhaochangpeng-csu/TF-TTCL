#!/usr/bin/env bash
# Paired image controls; run inside cp-experiments. Each shard owns one HCU.
set -euo pipefail
root="${VIEW_ROOT:-/data/cp-experiments/tf-ttcl-hygon-20261124}"
project="${VIEW_PROJECT:?Set frozen source directory}"
data="${VIEW_DATA:?Set frozen scored development data directory}"
: "${VIEW_MANIFEST_SHA:?Set frozen dataset manifest SHA256}"
: "${VIEW_PRIOR_TRAIN:?Set first train inference}"
: "${VIEW_PRIOR_VAL:?Set validation inference}"
: "${VIEW_PRIOR_FRESH:?Set second train inference}"
: "${VIEW_PRIOR_SELECTOR:?Set third train inference}"
: "${VIEW_STACK_ID:?Set immutable software stack identity}"
model="${VIEW_MODEL:-$root/modelscope_test}"
weights="${VIEW_WEIGHT_MANIFEST:-$root/weight_hash_verified.json}"
evaluator="${VIEW_MMF_EVALUATOR:-$root/textvqa_rescore_project_280c1a7/m4c_evaluators.py}"
count="${VIEW_COUNT:-20}"
[[ "$count" == 20 || "$count" == 400 ]] || { echo 'Need count 20 or 400' >&2; exit 2; }
[[ "$VIEW_MANIFEST_SHA" =~ ^[0-9a-f]{64}$ ]] || { echo 'Invalid manifest SHA' >&2; exit 2; }
cd "$project"
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
out="${VIEW_OUTPUT_ROOT:-$root/results/textvqa_view_control_v1}_${count}"
smoke="${VIEW_OUTPUT_ROOT:-$root/results/textvqa_view_control_v1}_20"
port_base=20600
if [[ "$count" == 400 ]]; then port_base=20700; fi
if [[ -e "$out" && "${VIEW_RESUME:-0}" != 1 ]]; then echo "Output exists: $out" >&2; exit 2; fi
devices="${VIEW_DEVICES:-auto}"
if [[ "$devices" == auto ]]; then
  devices=$(python - "${VIEW_GPU_COUNT:-3}" <<'PY'
import re, subprocess, sys
n = int(sys.argv[1])
if not 1 <= n <= 8: raise SystemExit('Need 1 to 8 HCU devices')
s = subprocess.check_output(['/opt/hyhal/bin/hy-smi','--showmemuse','--showuse'], text=True)
d = {(int(i), k):float(v) for i,k,v in re.findall(r'HCU\[(\d+)\]\s*:\s*(HCU use \(%\)|HCU memory use \(%\)):\s*([0-9.]+)', s)}
ids = [i for i in range(8) if all(d.get((i,k)) == 0 for k in ('HCU use (%)','HCU memory use (%)'))]
if len(ids) < n: raise SystemExit('Not enough idle HCU devices')
print(','.join(map(str, ids[:n])))
PY
  )
fi
IFS=',' read -r -a gpu <<< "$devices"
n="${#gpu[@]}"
(( n >= 1 && n <= 8 && n <= count )) || { echo 'Invalid shard count' >&2; exit 2; }
check_idle() {
  python - "$devices" <<'PY'
import re, subprocess, sys
ids=sys.argv[1].split(',')
if len(set(ids))!=len(ids) or any(not x.isdigit() or not 0<=int(x)<8 for x in ids): raise SystemExit('Invalid HCU devices')
s=subprocess.check_output(['/opt/hyhal/bin/hy-smi','--showmemuse','--showuse'],text=True)
d={(int(i),k):float(v) for i,k,v in re.findall(r'HCU\[(\d+)\]\s*:\s*(HCU use \(%\)|HCU memory use \(%\)):\s*([0-9.]+)',s)}
if not all(d.get((int(i),k))==0 for i in ids for k in ('HCU use (%)','HCU memory use (%)')): raise SystemExit('Selected HCU device busy')
PY
}
check_idle
for ((i=0; i<n; i++)); do
  python -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.close()' "$((port_base+i))"
done
common=(--inference "$data/inference.jsonl" --subset-manifest "$data/manifest.json"
  --subset-manifest-sha256 "$VIEW_MANIFEST_SHA" --excluded-inference "$VIEW_PRIOR_TRAIN"
  --excluded-inference "$VIEW_PRIOR_VAL" --excluded-inference "$VIEW_PRIOR_FRESH"
  --excluded-inference "$VIEW_PRIOR_SELECTOR")
run_common=("${common[@]}" --output "$out" --model-path "$model" --weight-manifest "$weights"
  --count "$count" --shard-count "$n" --stack-id "$VIEW_STACK_ID")
python scripts/run_hygon_textvqa_view_control.py "${run_common[@]}" --shard-index 0 \
  --device-id "${gpu[0]}" --check-only
mkdir -p "$out/logs"
logrun=$(mktemp -d "$out/logs/run.XXXXXXXX")
if [[ "$count" == 400 ]]; then
  python -c 'from pathlib import Path; from scripts.rescore_textvqa_mmf import load_evaluator; import sys; load_evaluator(Path(sys.argv[1]))' "$evaluator"
  OMP_NUM_THREADS="${VIEW_AUDIT_THREADS:-8}" MKL_NUM_THREADS="${VIEW_AUDIT_THREADS:-8}" \
    python scripts/audit_textvqa_view_control.py "${common[@]}" --output "$smoke" --count 20 \
      --shard-count "${VIEW_SMOKE_SHARDS:-$n}" --model-path "$model" --weight-manifest "$weights" \
      --stack-id "$VIEW_STACK_ID" --report "$logrun/smoke-recheck.json"
fi
check_idle
printf 'count=%s devices=%s stack=%s logs=%s start=%s\n' "$count" "$devices" "$VIEW_STACK_ID" "$logrun" "$(date -Is)"
services=(); workers=()
cleanup() {
  for pid in "${workers[@]}" "${services[@]}"; do kill -- "-$pid" 2>/dev/null || true; done
  for _ in $(seq 1 20); do
    active=0
    for pid in "${workers[@]}" "${services[@]}"; do if kill -0 -- "-$pid" 2>/dev/null; then active=1; fi; done
    [[ "$active" == 0 ]] && break
    sleep 1
  done
  for pid in "${workers[@]}" "${services[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  for pid in "${workers[@]}" "${services[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((i=0; i<n; i++)); do
  setsid env HIP_VISIBLE_DEVICES="${gpu[$i]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    vllm serve "$model" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 \
    --port "$((port_base+i))" --trust-remote-code --gpu-memory-utilization 0.75 --max-model-len 32768 \
    >"$logrun/vllm-$i.log" 2>&1 &
  services+=("$!")
done
ready=0
for _ in $(seq 1 600); do
  all_ready=1
  for ((i=0; i<n; i++)); do
    kill -0 "${services[$i]}" 2>/dev/null || { echo "Model service $i exited" >&2; exit 3; }
    curl --silent --max-time 2 --fail "http://127.0.0.1:$((port_base+i))/health" >/dev/null || all_ready=0
  done
  if [[ "$all_ready" == 1 ]]; then ready=1; break; fi
  sleep 2
done
[[ "$ready" == 1 ]] || { echo 'Model service timeout' >&2; exit 4; }
for ((i=0; i<n; i++)); do
  setsid env OMP_NUM_THREADS="${VIEW_WORKER_THREADS:-8}" MKL_NUM_THREADS="${VIEW_WORKER_THREADS:-8}" \
    python scripts/run_hygon_textvqa_view_control.py "${run_common[@]}" --shard-index "$i" \
      --device-id "${gpu[$i]}" --base-url "http://127.0.0.1:$((port_base+i))/v1" >"$logrun/worker-$i.log" 2>&1 &
  workers+=("$!")
done
while (( ${#workers[@]} )); do
  completed=''
  if ! wait -n -p completed "${workers[@]}" "${services[@]}"; then echo "Process failed: ${completed:-unknown}" >&2; exit 5; fi
  worker_found=0; pending=()
  for pid in "${workers[@]}"; do if [[ "$pid" == "$completed" ]]; then worker_found=1; else pending+=("$pid"); fi; done
  [[ "$worker_found" == 1 ]] || { echo "Model service exited unexpectedly: $completed" >&2; exit 5; }
  printf 'Worker pid=%s completed=%s\n' "$completed" "$(date -Is)"
  workers=("${pending[@]}")
done
cleanup; services=()
check_idle
OMP_NUM_THREADS="${VIEW_AUDIT_THREADS:-8}" MKL_NUM_THREADS="${VIEW_AUDIT_THREADS:-8}" \
  python scripts/audit_textvqa_view_control.py "${common[@]}" --output "$out" --count "$count" \
    --shard-count "$n" --model-path "$model" --weight-manifest "$weights" --stack-id "$VIEW_STACK_ID" \
    --report "$logrun/audit.json"
if [[ "$count" == 400 ]]; then
  OMP_NUM_THREADS="${VIEW_AUDIT_THREADS:-8}" MKL_NUM_THREADS="${VIEW_AUDIT_THREADS:-8}" \
    python scripts/score_textvqa_view_control.py "${common[@]}" --output-root "$out" \
      --labels "$data/labels.jsonl" --model-path "$model" --weight-manifest "$weights" \
      --mmf-evaluator "$evaluator" --score-output "$out/score_mmf.json" --count 400 \
      --shard-count "$n" --stack-id "$VIEW_STACK_ID"
fi
printf 'View-control inference, audit and applicable scoring completed: %s at %s\n' "$out" "$(date -Is)"
