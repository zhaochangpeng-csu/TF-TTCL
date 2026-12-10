#!/usr/bin/env bash
# One independent 20-item threshold multi-page DocVQA online stream.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}";probe="${MM_TTCL_DOCVQA_MULTIPAGE_PROBE_ROOT:?}";data="${MM_TTCL_DOCVQA_MULTIPAGE_INPUT:?}"
old=/data/cp-experiments/tf-ttcl-hygon-20261124;project="$runroot/project";out="$runroot/results";port=19800
mkdir -p "$out";cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-docvqa-multipage-direct MM_TTCL_CONTEXT_LIMIT=65536 MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
[[ "$(cat "$probe/results/exit-code")" == 0 ]]
top="${MM_TTCL_DOCVQA_MULTIPAGE_TOP_ROOT:?}"
[[ "$(cat "$top/results/exit-code")" == 0 ]]
python scripts/audit_mm_smoke.py "$top/results/run" --count 20 > "$out/top-half-audit.json"
python - "$probe" "$project" "$data" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.run_mm_direct import reject_labels
s,p,d=map(Path,sys.argv[1:]);result=json.loads((s/'results/probe.json').read_text());m=json.loads((d/'manifest.json').read_text());raw=(d/'inference.jsonl').read_bytes()
def fp(root):
 files=sorted((root/'core/multimodal').glob('*.py'))+sorted((root/'core/source/prompts').rglob('*.md'))+[root/'scripts/run_mm_direct.py']
 return [(str(f.relative_to(root)),hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]
if fp(s/'project')!=fp(p):raise SystemExit('Probe inference source differs')
if m['count']!=20 or m['labels_read'] is not False or m['subset']!='full multi-page smoke, ordered by estimated visual tokens' or hashlib.sha256(raw).hexdigest()!=m['inference_sha256'] or max(m['page_counts'])>44:raise SystemExit('Input manifest mismatch')
for line in raw.splitlines():reject_labels(json.loads(line))
i=m['ordered_ids'].index(result['sample_id']);v=result['response']
if result['labels_read'] is not False or result['page_count']!=m['page_counts'][i] or result['image_sha256']!=m['image_sha256'][i] or result['estimated_visual_tokens']!=max(m['estimated_visual_tokens']):raise SystemExit('Probe input mismatch')
if v['prompt_tokens']<=0 or v['prompt_tokens']>=65536 or v['completion_tokens']<=0 or len(v['logprobs'])!=v['completion_tokens'] or v['finish_reason']!='stop':raise SystemExit('Probe response invalid')
PY
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
for device in 0 1;do used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p');[[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%";exit 2; };done
python - <<'PY'
import socket
with socket.socket() as s:s.bind(('127.0.0.1',19800))
PY
service_pid=''
cleanup(){ if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi;hy-smi > "$out/hcu-after.txt" 2>&1 || true; }
trap cleanup EXIT;trap 'exit 130' INT;trap 'exit 143' TERM
setsid env HIP_VISIBLE_DEVICES=0 VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" --served-model-name Qwen/Qwen2.5-VL-7B-Instruct \
 --host 127.0.0.1 --port "$port" --trust-remote-code --gpu-memory-utilization 0.75 --max-model-len 65536 \
 --limit-mm-per-prompt '{"image":44}' > "$out/vllm.log" 2>&1 &
service_pid=$!;ready=0
for _ in $(seq 1 600);do kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited';exit 3; };if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null;then ready=1;break;fi;sleep 2;done
[[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout';exit 4; }
env HIP_VISIBLE_DEVICES=1 python scripts/run_mm_direct.py --inference "$data/inference.jsonl" --images "$data/images" \
 --output "$out/run" --dataset docvqa --open-partition cosine_0_5 --embedding "$old/embedding" --embedding-device cuda --count 20 --url "http://127.0.0.1:$port/v1"
cleanup;service_pid=''
python scripts/audit_mm_smoke.py "$out/run" --count 20 > "$out/audit.json"
echo 'Threshold multi-page DocVQA stream completed and audited; no labels read.'
