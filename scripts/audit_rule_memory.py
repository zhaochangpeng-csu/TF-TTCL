#!/usr/bin/env python3
"""Audit one complete label-free rule-memory stream without accessing targets."""
import argparse,json,math,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core.multimodal.rule_memory import OnlineRuleStore,RuleEntry,image_sha,assert_no_source_question,assert_no_specific_question_literal
from core.multimodal.tf_ttcl_direct_selection import strict_generation_ppl
from core.multimodal.tf_ttcl_direct_runner import raw_final_answer
from core.multimodal.schema import GenerationResponse
from scripts.audit_mm_smoke import ARMS,boxed_spans

def explicit_empty_box_abstention(part: dict, arm: str) -> str | None:
    """Recognize an actual empty boxed answer without inventing an option."""
    if part.get('final_answer') != '' or part.get('answer') != '': return None
    role='teacher' if arm=='greedy' else part.get('positive_role')
    selected=[c for c in part.get('calls',[]) if c.get('role')==role]
    if len(selected)!=1: return None
    response=selected[0].get('response',{});content=response.get('content','')
    if response.get('finish_reason')!='stop' or not isinstance(content,str): return None
    if not re.search(r'\\boxed\{\s*\}\s*$',content) or boxed_spans(content) or raw_final_answer(content): return None
    return role

def explicit_unboxed_miss(part: dict, arm: str) -> str | None:
    """Recognize an actual completed candidate that omitted \\boxed{} / Final answer without altering it."""
    if part.get('final_answer') != '' or part.get('answer') != '': return None
    role='teacher' if arm=='greedy' else part.get('positive_role')
    selected=[c for c in part.get('calls',[]) if c.get('role')==role]
    if len(selected)!=1: return None
    response=selected[0].get('response',{});content=response.get('content','')
    if response.get('finish_reason')!='stop' or not isinstance(content,str) or not content.strip(): return None
    if raw_final_answer(content): return None
    return role

def audit(root: Path,count: int, *, allow_empty_box_abstention: bool = False, allow_unboxed_miss: bool = False):
    m=json.loads((root/'manifest.json').read_text());rows=[json.loads(s) for s in (root/'predictions.jsonl').read_text().splitlines()]
    if m['status']!='completed' or m['processed']!=count or len(rows)!=count or m['labels_read'] is not False:
        raise ValueError('Incomplete or label-contaminated stream')
    store=OnlineRuleStore(root/'rules.sqlite',m['config_sha256']);rules,events=store.load()
    if store.verify_against_predictions(root/'predictions.jsonl')!=0 or len(events)!=count:
        raise ValueError('Rule transaction mismatch')
    summaries={'samples':count,'labels_read':False,'rule_count':len(rules),'verification_true':0,'verification_false':0,
               'verification_unknown':0,'verification_bypassed':0,'injected':0,'injection_capped':0,
               'injection_gated_confident':0,'accept_gated_fallback':0,'write_gated_low_consensus':0,'write_gated_easy':0,'write_gated_uncertain':0,
               'adjudication_runs':0,'adjudication_switched':0,'adjudication_confirmed':0,'adjudication_disagreed':0,
               'pool10_runs':0,'pool10_switched':0,'pool10_enhanced_image':0,
               'context_truncated':0,'rule_errors':0,'truncated_candidate_calls':[], 'explicit_empty_box_abstentions':[], 'unboxed_format_misses':[]}
    inject_gate=m.get('rule_inject_gate','always')
    accept_gate=m.get('rule_accept_gate','always')
    adjudicate=m.get('rule_adjudicate','none')
    fusion=m.get('rule_fusion','none')
    write_scope=m.get('rule_write_scope','all')
    min_support=m.get('rule_min_positive_support',1)
    open_dataset=m['dataset'] in ('textvqa','docvqa')
    for i,row in enumerate(rows):
        if row['sample_index']!=i or row['sample_id']!=m['ordered_ids'][i] or row['labels_read'] is not False: raise ValueError('Incorrect prediction order')
        if set(row['arms'])!=set(ARMS): raise ValueError('Missing experimental arm')
        existing=[r for r in rules if r.sample_index<i]
        if row['memory_size_before']!=len(existing): raise ValueError('Online memory size mismatch')
        lookup={r.rule_id:r for r in existing};records=row['rule_memory']['records']
        gated_confident=bool(row['rule_memory'].get('injection_gated_confident',False))
        if gated_confident:
            if inject_gate!='disagreement': raise ValueError('Unexpected injection_gated_confident when gate is disabled')
            if records or row['rule_memory']['injected_evidence_hashes']: raise ValueError('Confident gated sample must not retrieve or inject rules')
            nm=row['arms']['select_no_memory']
            if open_dataset:
                cand_texts={' '.join(c['response']['content'].strip().lower().split()) for c in nm.get('calls',[]) if 'role' in c}
                if len(cand_texts)!=1: raise ValueError('Open confident gate triggered without candidate unanimity')
            else:
                if nm.get('reason')!='all_same_positive_rule': raise ValueError('Closed confident gate triggered without unanimity')
            if row['arms']['tf_ttcl_mm_direct']['final_answer']!=nm['final_answer']: raise ValueError('Confident gated sample altered final answer')
            summaries['injection_gated_confident']+=1
        elif adjudicate=='contrastive_swap_nomem' or fusion in ('pool10_sc','pool10_visual_only','pool15_sc'):
            if records: raise ValueError('Memoryless ablation must not retrieve rules')
        elif {x['rule_id'] for x in records}!=set(lookup): raise ValueError('Retrieval audit missing eligible rules')
        pool10=row['rule_memory'].get('pool10')
        if pool10 is not None:
            if fusion=='none': raise ValueError('Unexpected pool10 metadata when fusion is disabled')
            summaries['pool10_runs']+=1
            if pool10.get('switched'): summaries['pool10_switched']+=1
            if pool10.get('enhanced_image_used'): summaries['pool10_enhanced_image']+=1
        adj=row['rule_memory'].get('adjudication')
        if adj is not None:
            if adjudicate=='none': raise ValueError('Unexpected adjudication metadata when adjudicate is disabled')
            if adjudicate=='rule_gated_swap' and not adj.get('rules_conditioned'):
                raise ValueError('rule_gated_swap ran adjudication without verified rules')
            summaries['adjudication_runs']+=1
            adj_calls=[c for c in row['arms']['tf_ttcl_mm_direct']['calls'] if c.get('purpose') in ('adjudicate_forward','adjudicate_swapped')]
            for ac in adj_calls:
                if ac.get('image_hashes')!=[row['image_hashes'][0]]: raise ValueError('Adjudication call image hash mismatch')
            if adj.get('switched'):
                if adj.get('forward_choice')!='challenger' or adj.get('swapped_choice')!='challenger':
                    raise ValueError('Adjudication switched without order-swap consensus')
                summaries['adjudication_switched']+=1
            else:
                if row['arms']['tf_ttcl_mm_direct']['final_answer']!=row['arms']['select_no_memory']['final_answer']:
                    raise ValueError('Non-switched adjudication altered final answer')
                if adj.get('status')=='confirmed_incumbent': summaries['adjudication_confirmed']+=1
                else: summaries['adjudication_disagreed']+=1
        accept_fallback=bool(row['rule_memory'].get('accept_gated_fallback',False))
        if accept_fallback:
            if accept_gate!='monotonic': raise ValueError('Unexpected accept_gated_fallback when accept_gate is disabled')
            nm=row['arms']['select_no_memory']
            if row['arms']['tf_ttcl_mm_direct']['final_answer']!=nm['final_answer']: raise ValueError('Monotonic fallback did not restore nomem answer')
            rm=row['rule_memory'].get('rejected_full_meta') or {}
            nm_sup=(1+sum(1 for _,s in (nm.get('similarity_ranking') or []) if float(s)>=0.5)) if open_dataset else len(nm.get('positive_roles',[]))
            full_key=(int(rm['support']),-int(rm['reason']=='tied_cluster_min_ppl'),-float(rm['ppl']))
            nm_key=(nm_sup,-int(nm.get('reason')=='tied_cluster_min_ppl'),-float(nm['positive_ppl']))
            if full_key>nm_key: raise ValueError('Monotonic fallback rejected a strict confidence gain')
            summaries['accept_gated_fallback']+=1
        if row['rule_memory'].get('write_gated_easy'):
            if write_scope!='hard_only' or row['written_rules']: raise ValueError('Invalid hard_only write gate state')
            nm=row['arms']['select_no_memory']
            if open_dataset:
                cand_texts={' '.join(c['response']['content'].strip().lower().split()) for c in nm.get('calls',[]) if 'role' in c}
                if len(cand_texts)!=1: raise ValueError('Hard-only easy write gate triggered without unanimity')
            else:
                if nm.get('reason')!='all_same_positive_rule': raise ValueError('Hard-only easy write gate triggered without unanimity')
            summaries['write_gated_easy']+=1
        if row['rule_memory'].get('write_gated_uncertain'):
            if write_scope!='unanimous_only' or row['written_rules']: raise ValueError('Invalid unanimous_only write gate state')
            nm=row['arms']['select_no_memory']
            if open_dataset:
                cand_texts={' '.join(c['response']['content'].strip().lower().split()) for c in nm.get('calls',[]) if 'role' in c}
                if len(cand_texts)==1: raise ValueError('Unanimous-only uncertain write gate triggered on unanimous sample')
            else:
                if nm.get('reason')=='all_same_positive_rule': raise ValueError('Unanimous-only uncertain write gate triggered on unanimous sample')
            summaries['write_gated_uncertain']+=1
        if row['rule_memory'].get('write_gated_low_consensus'):
            if min_support<=1 or row['written_rules']: raise ValueError('Invalid consensus write gate state')
            fl=row['arms']['tf_ttcl_mm_direct']
            actual_support=(1+sum(1 for _,s in (fl.get('similarity_ranking') or []) if float(s)>=0.5)) if (open_dataset and fl.get('similarity_ranking')) else len(fl.get('positive_roles',[]))
            if actual_support>=min_support: raise ValueError('Write gate triggered despite sufficient support')
            summaries['write_gated_low_consensus']+=1
        for kind in ('positive','negative'):
            sub=[x for x in records if x['kind']==kind]
            if [x['rank_in_kind'] for x in sub]!=list(range(1,len(sub)+1)): raise ValueError('Invalid rule ranking')
            if sum(x['top_k'] for x in sub)!=min(30,len(sub)): raise ValueError('Invalid Top-30')
            if any(sub[j]['similarity']<sub[j+1]['similarity'] for j in range(len(sub)-1)): raise ValueError('Rules not ordered by score')
        evidence=[]; injected_by_kind={'positive':0,'negative':0}; injected_evidence_rules=0
        evidence_injection=m.get('rule_evidence_injection','full')
        verify_calls={c['rule_id']:c for c in row['arms']['tf_ttcl_mm_direct']['calls'] if c.get('purpose')=='rule_applicability'}
        for x in records:
            rule=lookup[x['rule_id']]
            if x['sample_index']>=i or x['text']!=rule.text: raise ValueError('Rule provenance mismatch')
            if x['verification_status']=='bypassed':
                if m['rule_use_verifier'] or x['verification'] is not None or x['verification_reason']!='verification_ablation': raise ValueError('Invalid verifier ablation record')
                summaries['verification_bypassed']+=1
            elif x['verification'] is True: summaries['verification_true']+=1
            elif x['verification'] is False: summaries['verification_false']+=1
            elif x['reason'] in ('validation_unknown','context_limit_before_verification'): summaries['verification_unknown']+=1
            if m['rule_store']=='evidence' and m['rule_use_verifier'] and x['verification'] in (True,False):
                vc=verify_calls.get(rule.rule_id)
                if vc is None or vc.get('image_hashes')!=[row['image_hashes'][0],rule.image_hash]:
                    raise ValueError('Evidence verification call missing historical image')
                if m.get('rule_verifier_model') and vc.get('model')!=m['rule_verifier_model']:
                    raise ValueError('Decoupled verifier model mismatch in verification call')
            if x['reason']=='injection_cap': summaries['injection_capped']+=1
            summaries['context_truncated']+=int(x['context_truncated']); summaries['injected']+=int(x['injected'])
            if x['injected']:
                if not x['top_k'] or (x['verification'] is not True and not (not m['rule_use_verifier'] and x['verification_status']=='bypassed')) or x['context_truncated']: raise ValueError('Invalid rule injection')
                if m['rule_use_threshold'] and x['similarity']<m['rule_threshold']: raise ValueError('Rule injected below threshold')
                injected_by_kind[rule.kind]+=1
                if rule.image_path is not None:
                    injected_evidence_rules+=1
                    if image_sha(rule.image_path)!=rule.image_hash: raise ValueError('Historical image hash mismatch')
                    if evidence_injection=='full':
                        if x.get('image_hash')!=rule.image_hash: raise ValueError('Historical image hash mismatch')
                        evidence.append(rule.image_hash)
                    elif evidence_injection=='text_only':
                        if 'image_hash' in x or x.get('verified_image_hash')!=rule.image_hash:
                            raise ValueError('Decoupled text_only injection hash mismatch')
                    elif evidence_injection=='bounded_image':
                        if x.get('verified_image_hash')!=rule.image_hash:
                            raise ValueError('Bounded evidence verified_image_hash mismatch')
                        if 'image_hash' in x:
                            if x['image_hash']!=rule.image_hash: raise ValueError('Historical image hash mismatch')
                            evidence.append(rule.image_hash)
                    else:
                        raise ValueError('Unknown evidence_injection mode: '+str(evidence_injection))
        cap=m.get('rule_max_injected_per_kind')
        if cap is not None and any(v>cap for v in injected_by_kind.values()):
            raise ValueError('Injected rules exceed max_injected_per_kind cap')
        if evidence_injection=='text_only' and evidence:
            raise ValueError('text_only evidence injection must not attach historical images')
        if evidence_injection=='bounded_image' and len(evidence)!=min(1,injected_evidence_rules):
            raise ValueError('bounded_image evidence injection count mismatch')
        if evidence!=row['rule_memory']['injected_evidence_hashes']: raise ValueError('Injected evidence order mismatch')
        summaries['rule_errors']+=len(row['rule_memory']['errors'])
        expected_entries=[r.to_dict() for r in rules if r.sample_index==i]
        if sorted(expected_entries,key=lambda z:z['rule_id'])!=sorted(row['written_rules'],key=lambda z:z['rule_id']): raise ValueError('Persisted rules differ from prediction')
        for value in row['written_rules']:
            rule=RuleEntry.from_dict(value)
            assert_no_source_question(rule.text,row['original_question'])
            assert_no_specific_question_literal(rule.text,row['original_question'])
            if rule.trajectory is not None: assert_no_source_question(rule.trajectory,row['original_question'])
            selected_role=row['arms']['tf_ttcl_mm_direct']['positive_role' if rule.kind=='positive' else 'negative_role']
            if rule.source_role!=selected_role: raise ValueError('Rule source is not the selected representative')
            if m['rule_store']=='text' and rule.image_path is not None: raise ValueError('Text rule contains evidence')
            if m['rule_store']=='evidence':
                selected=[c for c in row['arms']['tf_ttcl_mm_direct']['calls'] if c.get('role')==rule.source_role]
                if len(selected)!=1 or selected[0]['image_hashes'][0]!=rule.image_hash or selected[0]['response']['content']!=rule.trajectory:
                    raise ValueError('Rule evidence differs from selected candidate')
                if image_sha(rule.image_path)!=rule.image_hash: raise ValueError('Stored evidence image changed')
        if m.get('rule_summarizer_model'):
            for sc in row['arms']['tf_ttcl_mm_direct']['calls']:
                if sc.get('purpose') in ('rule_summary','rule_content_check') and sc.get('model')!=m['rule_summarizer_model']:
                    raise ValueError('Decoupled summarizer model mismatch in summary call')
        for arm in ARMS:
            part=row['arms'][arm]; final=part.get('final_answer','')
            if m['dataset'] in ('textvqa','docvqa'):
                role='teacher' if arm=='greedy' else part['positive_role']
                selected=[c['response']['content'] for c in part['calls'] if c.get('role')==role]
                if len(selected)!=1 or not final.strip() or selected[0]!=final: raise ValueError('Open answer was not preserved')
            elif (0,len(final)) not in boxed_spans(final):
                role=explicit_empty_box_abstention(part,arm) if allow_empty_box_abstention else None
                if role is not None:
                    summaries['explicit_empty_box_abstentions'].append({'index':i,'sample_id':row['sample_id'],'arm':arm,'role':role})
                elif (allow_unboxed_miss or m['dataset']=='chartqa') and (u_role := explicit_unboxed_miss(part,arm)) is not None:
                    summaries['unboxed_format_misses'].append({'index':i,'sample_id':row['sample_id'],'arm':arm,'role':u_role})
                else:
                    raise ValueError('Closed answer missing box')
            for call in part['calls']:
                if 'role' not in call: continue
                resp=GenerationResponse(**call['response'])
                if m.get('require_complete_candidates') and resp.finish_reason!='stop': raise ValueError('Incomplete candidate generation')
                if not math.isclose(strict_generation_ppl(resp),call['ppl'],rel_tol=1e-9): raise ValueError('PPL mismatch')
                expected=list(row['image_hashes']);role=call['role']
                if role.startswith('v2_') and pool10 is not None:
                    expected=[pool10['view2_image_hash']]
                elif m['rewrite_mode'] not in ('baseline','none') and arm in ('select_no_memory','tf_ttcl_mm_direct') and role.startswith('student_'):
                    expected=[row['rewrites'][int(role.split('_')[1])-1]['image_hash']]
                if arm=='tf_ttcl_mm_direct' and not accept_fallback: expected+=evidence
                if call['image_hashes']!=expected: raise ValueError('Candidate images do not match current input and retrieved evidence')
                if resp.finish_reason=='length': summaries['truncated_candidate_calls'].append({'index':i,'arm':arm,'role':role})
    return summaries

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--count',type=int,required=True)
    p.add_argument('--allow-unboxed-miss',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.root,a.count,allow_unboxed_miss=a.allow_unboxed_miss),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
