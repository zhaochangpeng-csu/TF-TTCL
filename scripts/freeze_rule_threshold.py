#!/usr/bin/env python3
"""Freeze dev-only rule threshold; no benchmark labels are used."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.rule_memory import freeze_development_threshold
from scripts.audit_rule_memory import audit
from scripts.run_mm_direct import reject_labels

def freeze(root: Path,evaluation: Path,output: Path):
    m=json.loads((root/'manifest.json').read_text());n=len(m['ordered_ids'])
    if m.get('rule_phase')!='calibration' or not m.get('rule_use_verifier') or m.get('rule_threshold')!=-1.0:
        raise ValueError('Need completed, unfiltered calibration with the frozen VLM verifier')
    audit(root,n)
    rows=[json.loads(x) for x in (root/'predictions.jsonl').read_text().splitlines()]
    evaluation_rows=[json.loads(x) for x in evaluation.read_text().splitlines() if x.strip()]
    for row in evaluation_rows: reject_labels(row)
    dev_ids=[m['dataset']+':'+x for x in m['ordered_ids']]
    eval_ids=[m['dataset']+':'+str(x['id']) for x in evaluation_rows]
    records=[]
    for row in rows:
        for item in row['rule_memory']['records']:
            if item['top_k'] and type(item['verification']) is bool:
                records.append({'sample_id':m['dataset']+':'+row['sample_id'],'query_mode':m['rule_query_mode'],
                                'rule_id':item['rule_id'],'similarity':item['similarity'],
                                'vlm_applicable':item['verification']})
    return freeze_development_threshold(query_mode=m['rule_query_mode'],development_ids=dev_ids,
          evaluation_ids=eval_ids,calibration_records=records,identity=m['rule_threshold_identity'],output=output)

def main():
    p=argparse.ArgumentParser();p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--evaluation-inference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); t=freeze(a.calibration,a.evaluation_inference,a.output)
    print(json.dumps({'threshold':t.value,'query_mode':t.query_mode,'development_count':len(t.development_ids),
                      'provenance_sha256':t.provenance_sha256,'labels_read':False,
                      'note':'F1 uses frozen VLM applicability judgments, not gold correctness.'},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
