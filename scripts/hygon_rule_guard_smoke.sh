#!/usr/bin/env bash
# Four independent 20-sample streams, covering both datasets, stores and queries;
# one stream also exercises actual image rewriting and evidence provenance.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}";project="$runroot/project";out="$runroot/results"
old=/data/cp-experiments/tf-ttcl-hygon-20261124
assets=/data/cp-experiments/mm-ttcl-assets-20261210
mkdir -p "$out";cd "$project"
export MM_TTCL_SOURCE_ID=base-4e9465b-rule-memory MM_TTCL_CONTEXT_LIMIT=32768 MM_TTCL_CANDIDATE_MAX_TOKENS=1024
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTHONPATH="$assets/Qwen3-VL-Embedding-repo:$assets/qwen-vl-utils-client:$project"
python -m unittest discover -s tests -q > "$out/unit-tests.log" 2>&1
hy-smi > "$out/hcu-before.txt"
for device in 0 1 2 3 4 5 6 7;do
 used=$(hy-smi -d "$device" --showmemuse | sed -n 's/.*memory use (%): //p')
 [[ "$used" == 0 ]] || { echo "HCU $device not idle: $used%";exit 2; }
done
python - <<'PY'
import socket
for port in range(19630,19634):
 with socket.socket() as s:s.bind(('127.0.0.1',port))
PY
worker() (
 set -euo pipefail
 dataset="$1";store="$2";query="$3";rewrite="$4";device="$5";port="$6"
 dir="$out/${dataset}_${store}_${query}_${rewrite}";mkdir -p "$dir";service_pid=''
 cleanup(){
  if [[ -n "$service_pid" ]];then kill -- "-$service_pid" 2>/dev/null || true;wait "$service_pid" 2>/dev/null || true;fi
  hy-smi -d "$device" --showmemuse > "$dir/vlm-hcu-after.txt" 2>&1 || true
  hy-smi -d "$((device+4))" --showmemuse > "$dir/embedding-hcu-after.txt" 2>&1 || true
 }
 trap cleanup EXIT;trap 'exit 130' INT;trap 'exit 143' TERM
 setsid env HIP_VISIBLE_DEVICES="$device" VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve "$old/modelscope_test" \
  --served-model-name Qwen/Qwen2.5-VL-7B-Instruct --host 127.0.0.1 --port "$port" --trust-remote-code \
  --gpu-memory-utilization 0.75 --max-model-len 32768 > "$dir/vllm.log" 2>&1 &
 service_pid=$!;ready=0
 for _ in $(seq 1 600);do
  kill -0 "$service_pid" 2>/dev/null || { echo 'vLLM exited';exit 3; }
  if curl --silent --max-time 2 --fail "http://127.0.0.1:$port/health" >/dev/null;then ready=1;break;fi
  sleep 2
 done
 [[ "$ready" == 1 ]] || { echo 'vLLM readiness timeout';exit 4; }
 if [[ "$dataset" == scienceqa_img ]];then
  data="$old/project/data/multimodal/scienceqa_modelscope_train";inference="$data/dev400_tf_ttcl_mm_direct.inference.jsonl"
 else
  data="${MM_TTCL_SMOKE_TEXTVQA_DATA:-$old/project/data/multimodal/textvqa_train_tf_ttcl_mm_direct}";inference="$data/inference.jsonl"
 fi
 env HIP_VISIBLE_DEVICES="$((device+4))" python scripts/run_rule_memory.py \
  --inference "$inference" --images "$data/images" --output "$dir/run" --dataset "$dataset" \
  --embedding "$old/embedding" --rule-model "$assets/Qwen3-VL-Embedding-2B" \
  --official-code "$assets/Qwen3-VL-Embedding-repo" --vlm-model "$old/modelscope_test" \
  --url "http://127.0.0.1:$port/v1" --count 20 --store "$store" --query "$query" --rewrite-mode "$rewrite" --phase smoke
 cleanup;service_pid=''
 python scripts/audit_rule_memory.py "$dir/run" --count 20 > "$dir/audit.json"
)
pids=();names=()
for item in scienceqa_img:text:text:baseline scienceqa_img:evidence:image_text:baseline textvqa:text:text:baseline textvqa:evidence:image_text:image;do
 IFS=: read -r dataset store query rewrite <<< "$item";i=${#pids[@]};name="${dataset}_${store}_${query}_${rewrite}";mkdir -p "$out/$name"
 (set +e;echo "START=$(date -Is)";worker "$dataset" "$store" "$query" "$rewrite" "$i" "$((19630+i))";rc=$?;echo "END=$(date -Is)";echo "EXIT_CODE=$rc";echo "$rc" > "$out/$name/exit-code";exit "$rc") > "$out/$name/worker.log" 2>&1 &
 pids+=("$!");names+=("$name")
done
status=0
for i in "${!pids[@]}";do if wait "${pids[$i]}";then echo "${names[$i]} passed";else echo "${names[$i]} failed";status=1;fi;done
hy-smi > "$out/hcu-after.txt" 2>&1 || true
[[ "$status" == 0 ]] || exit "$status"
echo 'Four guard smoke streams completed and audited.'
