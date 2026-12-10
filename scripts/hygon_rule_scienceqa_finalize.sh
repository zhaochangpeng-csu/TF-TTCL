#!/usr/bin/env bash
# Freeze only after all four independent ScienceQA streams pass label-free audits.
set -euo pipefail
runroot="${MM_TTCL_RUN_ROOT:?}";project="$runroot/project";out="$runroot/results";splits=/data/cp-experiments/mm-ttcl-rule-scienceqa-splits-20261210
cd "$project";export PYTHONPATH="$project"
python - "$out" "$splits" <<'PY'
import hashlib,json,sys
from pathlib import Path
from scripts.audit_rule_memory import audit
from scripts.run_mm_direct import reject_labels
root,split=map(Path,sys.argv[1:]);m=json.loads((split/'manifest.json').read_text());a,b=m['splits']['calibration'],m['splits']['evaluation']
if m['answer_values_extracted'] is not False or a['count']!=50 or b['count']!=50:raise SystemExit('Invalid split isolation')
for k in ('ids','image_sha256'):
 if set(a[k])&set(b[k]):raise SystemExit('Split overlap: '+k)
for name in ('calibration','evaluation'):
 raw=(split/name/'inference.jsonl').read_bytes()
 if hashlib.sha256(raw).hexdigest()!=m['splits'][name]['inference_sha256']:raise SystemExit('Input hash mismatch')
 for line in raw.splitlines():reject_labels(json.loads(line))
shared=('code_sha256','model_revision','embedding_revision','rule_embedding_revision','rule_embedding_code_revision',
        'rule_embedding_dtype','rule_query_instruction','prompt_sha256','seed','candidate_max_tokens','require_complete_candidates',
        'context_limit','context_budget_margin','rewrite_mode','open_partition')
reference=None
for name in ('scienceqa_img_text_text','scienceqa_img_text_image_text','scienceqa_img_evidence_text','scienceqa_img_evidence_image_text'):
 d=root/name
 if (d/'exit-code').read_text().strip()!='0':raise SystemExit('Stream not successful: '+name)
 run=d/'run';v=json.loads((run/'manifest.json').read_text());audit(run,50)
 if v['labels_read'] is not False or v['rule_phase']!='calibration' or v['dataset']!='scienceqa_img':raise SystemExit('Invalid stream phase')
 if v['candidate_max_tokens']!=1024 or v['require_complete_candidates'] is not True:raise SystemExit('Incorrect generation policy')
 if v['ordered_ids']!=a['ids'] or [x[0] for x in v['image_hashes']]!=a['image_sha256'] or v['input_sha256']!=a['inference_sha256']:raise SystemExit('Stream input mismatch')
 expected=name.removeprefix('scienceqa_img_')
 if expected!=v['rule_store']+'_'+v['rule_query_mode']:raise SystemExit('Stream configuration mismatch')
 settings={k:v.get(k) for k in shared}
 if reference is None:reference=settings
 elif settings!=reference:raise SystemExit('Streams differ in frozen settings')
PY
[[ ! -e "$out/thresholds" && ! -e "$out/thresholds.pending" ]]
mkdir "$out/thresholds.pending"
for name in scienceqa_img_text_text scienceqa_img_text_image_text scienceqa_img_evidence_text scienceqa_img_evidence_image_text;do
 python scripts/freeze_rule_threshold.py --calibration "$out/$name/run" --evaluation-inference "$splits/evaluation/inference.jsonl" \
  --output "$out/thresholds.pending/$name.json" > "$out/thresholds.pending/$name.log"
done
mv "$out/thresholds.pending" "$out/thresholds"
sha256sum "$out"/thresholds/*.json > "$out/thresholds-sha256.txt"
utils_msg='All ScienceQA thresholds frozen on development-only VLM applicability judgments; no benchmark targets read.'
echo "$utils_msg"
