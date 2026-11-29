#!/usr/bin/env bash
# Single-page, label-free DocVQA-2026 smoke. Run inside the Hygon container.
set -euo pipefail
root="${DOC_ROOT:-/data/cp-experiments/tf-ttcl-hygon-20261124}"
project="${DOC_PROJECT:?Set immutable project directory}"
input="${DOC_INPUT:?Set public/inference.jsonl}"
manifest="${DOC_MANIFEST:?Set frozen selection manifest}"
preflight="${DOC_PREFLIGHT:?Set CPU processor preflight report}"
model="${DOC_MODEL:-$root/modelscope_test}"
weights="${DOC_WEIGHT_MANIFEST:-$root/weight_hash_verified.json}"
out="${DOC_OUTPUT:?Set new output directory}"
: "${DOC_INPUT_SHA:?Set expected input SHA256}"
: "${DOC_MANIFEST_SHA:?Set expected selection manifest SHA256}"
: "${DOC_PREFLIGHT_SHA:?Set expected processor preflight SHA256}"
: "${DOC_WEIGHT_MANIFEST_SHA:?Set expected weight manifest SHA256}"
: "${DOC_STACK_ID:?Set software stack identity}"
: "${DOC_SOURCE_ID:?Set frozen project identity (commit or snapshot hash)}"
count="${DOC_GPU_COUNT:-4}"
port_base="${DOC_PORT_BASE:-20800}"
[[ "$count" =~ ^[1-8]$ && "$port_base" =~ ^[0-9]+$ ]] || { echo 'Invalid count or port' >&2; exit 2; }
((port_base >= 1024 && port_base + count - 1 <= 65535)) || { echo 'Invalid port range' >&2; exit 2; }
[[ ! -e "$out" ]] || { echo "Output exists: $out" >&2; exit 2; }
mkdir -p "$(dirname "$out")"
mkdir "$out" || exit 2
mkdir "$out/logs"
exec > >(tee -a "$out/logs/launcher.log") 2>&1
trap 'rc=$?; printf "finished=%s exit_code=%s stage=preflight\n" "$(date -Is)" "$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export DOC_SOURCE_ID DOC_STACK_ID
printf 'started=%s project=%s model=%s stack=%s\n' "$(date -Is)" "$project" "$model" "$DOC_STACK_ID"
cd "$project"
export PYTHONPATH="$project${PYTHONPATH:+:$PYTHONPATH}"
# Every check is label-free. Do not reread weight shards: verify small files and
# record the pinned prior weight manifest, shard sizes and modification times.
python - "$input" "$manifest" "$preflight" "$model" "$weights" "$DOC_INPUT_SHA" "$DOC_MANIFEST_SHA" "$DOC_PREFLIGHT_SHA" "$DOC_WEIGHT_MANIFEST_SHA" "$out" <<'PY'
import hashlib, json, re, sys
from pathlib import Path
from scripts.run_docvqa2026_greedy_smoke import make_manifest
inp, manifest, preflight, model, weights = map(Path, sys.argv[1:6])
expected = sys.argv[6:10]
out=Path(sys.argv[10])
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
    return h.hexdigest()
for p, x in zip((inp,manifest,preflight,weights),expected):
    if not re.fullmatch(r'[0-9a-f]{64}',x) or sha(p)!=x:
        raise SystemExit('Pinned file hash mismatch: '+str(p))
sel=json.loads(manifest.read_text()); report=json.loads(preflight.read_text()); gate=json.loads(weights.read_text())
if sel != make_manifest(inp): raise SystemExit('Selection manifest mismatch')
if report.get('labels_read') is not False or report.get('input_sha256')!=expected[0] or report.get('selection_manifest_sha256')!=expected[1]:
    raise SystemExit('Preflight provenance mismatch')
if (Path(report.get('model_path','')).resolve()!=model.resolve() or report.get('context_limit')!=32768
    or report.get('generation_reserve')!=512): raise SystemExit('Preflight model or token budget mismatch')
rows=report.get('rows',[]); selected=sel.get('selected',[])
if len(rows)!=20 or len(selected)!=20 or [r.get('id') for r in rows] != [r.get('id') for r in selected]:
    raise SystemExit('Preflight must cover all 20 selected questions in order')
for r,s in zip(rows, selected):
    if r.get('status')!='ok' or r.get('capacity')!='unknown' or len(r.get('pages',[]))!=1:
        raise SystemExit('Preflight has error or clear overflow for '+str(r.get('id')))
    if [p.get('sha256') for p in r['pages']] != s['image_hashes']:
        raise SystemExit('Preflight image mismatch')
config=model/'preprocessor_config.json'
if report.get('processor_config_sha256') != sha(config): raise SystemExit('Processor config changed')
entries=gate.get('files',{})
if gate.get('verified') is not True or not isinstance(entries,dict) or not entries: raise SystemExit('Weight gate invalid')
shards={p.name for p in model.glob('*.safetensors') if p.is_file()}
metadata={p.name for p in model.iterdir() if p.is_file() and (p.name.startswith(('tokenizer','preprocessor','processor','vocab','merges')) or p.name in ('config.json','special_tokens_map.json'))}
if not shards or not shards.issubset(entries) or not metadata.issubset(entries) or 'config.json' not in metadata or not any(n.startswith('tokenizer') for n in metadata):
    raise SystemExit('Weight gate incomplete')
shard_stats={}
for name,hashval in entries.items():
    p=(model/name).resolve()
    if not p.is_relative_to(model.resolve()) or not p.is_file() or not re.fullmatch(r'[0-9a-fA-F]{64}',str(hashval)):
        raise SystemExit('Invalid weight manifest entry')
    if name in shards:
        st=p.stat(); shard_stats[name]={'size':st.st_size,'mtime_ns':st.st_mtime_ns}
    elif sha(p)!=hashval.lower(): raise SystemExit('Model metadata hash mismatch: '+name)
provenance={'input_sha256':expected[0], 'selection_sha256':expected[1], 'preflight_sha256':expected[2],
            'weight_manifest_sha256':expected[3], 'weight_gate_previously_verified':True,
            'model_shards_not_rehashed_at_launch':True,'shard_stats':shard_stats,
            'processor_config_sha256':sha(config), 'model_path':str(model.resolve()),
            'project_path':str(Path.cwd().resolve()), 'source_id':__import__('os').environ['DOC_SOURCE_ID'],
            'stack_id':__import__('os').environ['DOC_STACK_ID'], 'runner_sha256':sha(Path('scripts/run_docvqa2026_greedy_smoke.py')),
            'launcher_sha256':sha(Path('scripts/run_hygon_docvqa2026_smoke.sh')),
            'labels_read':False}
(out/'provenance.json').write_text(json.dumps(provenance,indent=2,sort_keys=True)+'\n')
PY
# Both utilization and memory must be exactly zero. Unknown readings fail closed.
devices=$(python - "$count" <<'PY'
import re,subprocess,sys
s=subprocess.check_output(['/opt/hyhal/bin/hy-smi','--showmemuse','--showuse'],text=True)
d={(int(i),k):float(v) for i,k,v in re.findall(r'HCU\[(\d+)\]\s*:\s*(HCU use \(%\)|HCU memory use \(%\)):\s*([0-9.]+)',s)}
ids=[i for i in range(8) if all(d.get((i,k))==0 for k in ('HCU use (%)','HCU memory use (%)'))]
n=int(sys.argv[1])
if len(ids)<n: raise SystemExit('Not enough idle devices')
print(','.join(map(str,ids[:n])))
PY
)
IFS=',' read -r -a gpu <<< "$devices"
for ((i=0;i<count;i++)); do
  python -c 'import socket,sys; s=socket.socket(); s.bind(("127.0.0.1",int(sys.argv[1]))); s.close()' "$((port_base+i))"
done
printf 'preflight=passed count=20 devices=%s ports=%s-%s started_services=%s\n' "$devices" "$port_base" "$((port_base+count-1))" "$(date -Is)"
services=(); workers=()
cleanup() {
  local rc=$? idle=0
  trap - EXIT INT TERM
  for pid in "${workers[@]}" "${services[@]}"; do kill -- "-$pid" 2>/dev/null || true; done
  for _ in $(seq 1 20); do
    local active=0
    for pid in "${workers[@]}" "${services[@]}"; do kill -0 -- "-$pid" 2>/dev/null && active=1 || true; done
    [[ "$active" == 0 ]] && break
    sleep 1
  done
  for pid in "${workers[@]}" "${services[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  for pid in "${workers[@]}" "${services[@]}"; do wait "$pid" 2>/dev/null || true; done
  for _ in $(seq 1 30); do
    if python - "$devices" <<'PY'
import re,subprocess,sys
s=subprocess.check_output(['/opt/hyhal/bin/hy-smi','--showmemuse','--showuse'],text=True)
d={(int(i),k):float(v) for i,k,v in re.findall(r'HCU\[(\d+)\]\s*:\s*(HCU use \(%\)|HCU memory use \(%\)):\s*([0-9.]+)',s)}
if not all(d.get((int(i),k))==0 for i in sys.argv[1].split(',') for k in ('HCU use (%)','HCU memory use (%)')): raise SystemExit(1)
PY
    then idle=1; break; fi
    sleep 1
  done
  if [[ "$idle" != 1 ]]; then echo 'ERROR: selected device utilization/memory not verified idle after cleanup'; ((rc==0)) && rc=1; fi
  printf 'finished=%s exit_code=%s devices_idle=%s\n' "$(date -Is)" "$rc" "$idle"
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
for ((i=0;i<count;i++)); do
  printf 'service_shard=%s device=%s port=%s\n' "$i" "${gpu[$i]}" "$((port_base+i))"
  setsid env HIP_VISIBLE_DEVICES="${gpu[$i]}" VLLM_USE_FLASHINFER_SAMPLER=0 \
    vllm serve "$model" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 \
    --port "$((port_base+i))" --trust-remote-code --gpu-memory-utilization 0.75 --max-model-len 32768 \
    >"$out/logs/vllm-$i.log" 2>&1 &
  services+=("$!")
done
ready=0
for _ in $(seq 1 600); do
  all_ready=1
  for ((i=0;i<count;i++)); do
    kill -0 "${services[$i]}" 2>/dev/null || { echo "Service $i failed"; exit 3; }
    curl --silent --max-time 2 --fail "http://127.0.0.1:$((port_base+i))/health" >/dev/null || all_ready=0
  done
  [[ "$all_ready" == 1 ]] && { ready=1; break; }
  sleep 2
done
[[ "$ready" == 1 ]] || { echo 'Service startup timed out'; exit 4; }
for ((i=0;i<count;i++)); do
  setsid env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 python scripts/run_docvqa2026_greedy_smoke.py \
    --inference "$input" --manifest "$manifest" --output "$out/shard-$i.jsonl" \
    --base-url "http://127.0.0.1:$((port_base+i))/v1" --worker "$i" --workers "$count" \
    >"$out/logs/worker-$i.log" 2>&1 &
  workers+=("$!")
done
pending=("${workers[@]}")
while (( ${#pending[@]} )); do
  completed=''
  if ! wait -n -p completed "${pending[@]}" "${services[@]}"; then echo "Process failed: ${completed:-unknown}"; exit 5; fi
  found=0; next=()
  for pid in "${pending[@]}"; do if [[ "$pid" == "$completed" ]]; then found=1; else next+=("$pid"); fi; done
  [[ "$found" == 1 ]] || { echo "Service exited unexpectedly: $completed"; exit 5; }
  printf 'worker_completed=%s time=%s\n' "$completed" "$(date -Is)"
  pending=("${next[@]}")
done
printf 'All workers completed; cleanup follows. No scoring was performed.\n'
