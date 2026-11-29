#!/usr/bin/env python3
"""Predeclared surface-aligned cross-view replay on a previously scored stream.

No model or memory changes. Group stage is label-free; score stage verifies
the frozen grouping and source row hashes before opening isolated labels.
Cross-view agreement is correlated and lexical, not independent evidence.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.datasets import _extract_answers
from core.multimodal.textvqa_view_control import vote
from scripts.compare_textvqa_format_memory import contrast
from scripts.create_label_isolated_subset import sha256_file
from scripts.inspect_textvqa_observation_alignment import classify
from scripts.rescore_textvqa_mmf import MMF_REVISION, MMF_SHA256, load_evaluator, score_one

VERSION = 'textvqa_aligned_cross_view_replay_v2'
ALIGNMENT_SHA = '77895fdc877f80a980b9f2a973b88fe9385a4cb5885af753cf43b401cfa78f05'
AUDIT_SHA = 'ff91f6c88ff5f94104f961fd1c3101a17dc9b06ec44a5cc5ddf6d12881fd8c2e'
LABEL_SHA = '45ff8b3d3cabebd4126d3d16c09a293665c3d6da47d051250bd15c367328c6b7'
ROLES = ('greedy', 'jpeg_1', 'jpeg_2', 'unsharp_1', 'unsharp_2', 'contrast_1', 'contrast_2')
VIEW = {'greedy': 'jpeg', 'jpeg_1': 'jpeg', 'jpeg_2': 'jpeg', 'unsharp_1': 'unsharp',
        'unsharp_2': 'unsharp', 'contrast_1': 'contrast', 'contrast_2': 'contrast'}


def decide(candidates):
    """One frozen label-free rule; earliest candidate breaks the final tie."""
    if set(ROLES) - set(candidates): raise ValueError('Missing candidate')
    greedy = candidates['greedy']
    greedy_group = classify(greedy['response']['content'])
    if greedy_group != 'answer_not_in_observed':
        return {'role': 'greedy', 'seven_vote_role': 'greedy',
                'reason': 'greedy_not_in_target_group', 'clusters': []}
    # Identical trigger and candidate budget: unmodified seven-candidate vote.
    seven_role = vote([{**candidates[r], 'name': r} for r in ROLES])['selected_name']
    by_answer = defaultdict(list)
    for position, role in enumerate(ROLES):
        c = candidates[role]
        if (c['format_ok'] and c['answer'] and c['answer'] != greedy['answer']
                and classify(c['response']['content']) == 'answer_in_observed'):
            by_answer[c['answer']].append((position, role, VIEW[role], c['raw_answer']))
    clusters = []
    for answer, members in by_answer.items():
        views = sorted({x[2] for x in members})
        if len(views) >= 2:
            clusters.append({'answer': answer, 'views': views, 'roles': [x[1] for x in members],
                             'raw_answers': [x[3] for x in members],
                             'raw_answer_variants': sorted({x[3] for x in members}),
                             'first_position': min(x[0] for x in members), 'votes': len(members)})
    clusters.sort(key=lambda x: (-len(x['views']), -x['votes'], x['first_position']))
    if not clusters:
        return {'role': 'greedy', 'seven_vote_role': seven_role,
                'reason': 'no_aligned_cross_view_cluster', 'clusters': []}
    return {'role': clusters[0]['roles'][0], 'seven_vote_role': seven_role,
            'reason': 'aligned_cross_view_cluster', 'clusters': clusters}


def group(source, alignment, original_audit):
    if sha256_file(alignment) != ALIGNMENT_SHA or sha256_file(original_audit) != AUDIT_SHA:
        raise ValueError('Frozen alignment or original audit hash mismatch')
    frozen, audit = json.loads(alignment.read_text()), json.loads(original_audit.read_text())
    if (frozen.get('labels_read'), audit.get('labels_read'), audit.get('status'), audit.get('count')) != (False, False, 'passed', 400):
        raise ValueError('Incomplete or non-label-free source')
    if frozen.get('original_audit_sha256') != AUDIT_SHA or frozen.get('row_sha256') != audit.get('row_sha256'):
        raise ValueError('Alignment and original audited rows differ')
    aligned = frozen.get('records', [])
    if len(aligned) != 400: raise ValueError('Expected 400 alignment records')
    records, rows = [], []
    for index, rec in enumerate(aligned):
        path = source / f'shard-{index%8:03d}-of-008' / f'row-{index:06d}.json'
        if sha256_file(path) != audit['row_sha256'].get(str(index)):
            raise ValueError('Source row differs from original audit')
        row = json.loads(path.read_text())
        candidate = row['candidates']['greedy']
        content = candidate['response']['content']
        if (index, str(row.get('sample_id')), row.get('labels_read'),
            hashlib.sha256(content.encode()).hexdigest(), classify(content)) != (
                rec.get('sample_index'), rec.get('sample_id'), False, rec.get('response_sha256'), rec.get('group')):
            raise ValueError('Alignment/source response differs')
        records.append({'sample_index': index, 'sample_id': rec['sample_id'],
                        'greedy_group': rec['group'], **decide(row['candidates'])})
        rows.append(row)
    if sum(r['greedy_group'] == 'answer_not_in_observed' for r in records) != 46:
        raise ValueError('Frozen target subgroup changed')
    return {'protocol': VERSION, 'labels_read': False, 'alignment_sha256': ALIGNMENT_SHA,
            'audit_sha256': AUDIT_SHA, 'records': records,
            'reason_counts': dict(Counter(r['reason'] for r in records)),
            'note': 'Exploratory lexical grouping on previously scored data; no labels or model calls.'}, rows


def summarize(decisions, rows, targets, evaluator):
    if len(decisions) != len(rows) or len(rows) != len(targets) or not rows:
        raise ValueError('Unequal paired inputs')
    g, selected, seven = [], [], []
    gate_cost = {'prompt_tokens': 0, 'completion_tokens': 0, 'latency_seconds': 0.0}
    full_cost = dict(gate_cost); greedy_cost = dict(gate_cost)
    oracle = Counter(); triggered = 0
    for index, (d, row, truth) in enumerate(zip(decisions, rows, targets)):
        if (d['sample_index'], d['sample_id']) != (index, str(row['sample_id'])):
            raise ValueError('Mismatched decision order')
        c = row['candidates']; greedy = c['greedy']
        gs = score_one(evaluator, greedy['raw_answer'], truth)
        chosen = score_one(evaluator, c[d['role']]['raw_answer'], truth)
        seven_score = score_one(evaluator, c[d['seven_vote_role']]['raw_answer'], truth)
        g.append(gs); selected.append(chosen); seven.append(seven_score)
        flagged = d['greedy_group'] == 'answer_not_in_observed'
        triggered += int(flagged)
        for key in gate_cost:
            unit = greedy['response'][key]
            greedy_cost[key] += unit
            full_cost[key] += sum(c[role]['response'][key] for role in ROLES)
            gate_cost[key] += unit + (sum(c[role]['response'][key] for role in ROLES[1:]) if flagged else 0)
        if d['clusters']:
            eligible = {role for cluster in d['clusters'] for role in cluster['roles']}
            best = max(score_one(evaluator, c[role]['raw_answer'], truth) for role in eligible)
            oracle['eligible_items'] += 1
            oracle['greedy_score_sum'] += gs
            oracle['forced_eligible_best_score_sum'] += best
            oracle['with_greedy_fallback_score_sum'] += max(gs, best)
            oracle['forced_best_improved'] += best > gs + 1e-12
            oracle['forced_best_worsened'] += best < gs - 1e-12
            oracle['forced_best_unchanged'] += abs(best-gs) <= 1e-12
            oracle['eligible_at_least_partial'] += best > 1e-12
            oracle['eligible_full_score'] += abs(best-1) <= 1e-12
            oracle['greedy_zero_correctable'] += gs <= 1e-12 and best > 1e-12
    def paired(old, new):
        delta = [b-a for a,b in zip(old, new)]
        return {**contrast(delta), 'improved_items': sum(x > 1e-12 for x in delta),
                'worsened_items': sum(x < -1e-12 for x in delta),
                'unchanged_items': sum(abs(x) <= 1e-12 for x in delta)}
    return {'metrics': {'greedy': sum(g)/len(g), 'aligned_gate': sum(selected)/len(selected),
                        'conditional_seven_vote': sum(seven)/len(seven)},
            'paired_gate_minus_greedy': paired(g, selected),
            'paired_seven_minus_greedy': paired(g, seven),
            'paired_gate_minus_seven': paired(seven, selected),
            'triggered_samples': triggered, 'logical_cost': {'greedy': greedy_cost,
                'conditional_gate_or_seven_7_candidate': gate_cost, 'all_samples_7_candidate': full_cost},
            'cross_view_qualified_oracle': dict(oracle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='stage', required=True)
    for stage in ('group', 'score'):
        p = subs.add_parser(stage)
        for name in ('source', 'alignment', 'original-audit', 'output'):
            p.add_argument('--'+name, required=True, type=Path)
        if stage == 'score':
            for name in ('groups', 'labels', 'mmf-evaluator'):
                p.add_argument('--'+name, required=True, type=Path)
    a = parser.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    grouped, rows = group(a.source, a.alignment, a.original_audit)
    if a.stage == 'group':
        result = grouped
    else:
        if json.loads(a.groups.read_text()) != grouped:
            raise ValueError('Saved label-free decisions differ from recomputation')
        evaluator = load_evaluator(a.mmf_evaluator)
        raw = a.labels.read_bytes()  # first target access, after grouping and source verification
        if hashlib.sha256(raw).hexdigest() != LABEL_SHA: raise ValueError('Wrong isolated labels')
        labels = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(labels) != 400 or [str(x['id']) for x in labels] != [x['sample_id'] for x in grouped['records']]:
            raise ValueError('Labels differ from frozen sample order')
        targets = [_extract_answers(x, x.get('choices', x.get('options', []))) for x in labels]
        result = {'protocol': VERSION, 'n': 400, 'groups_sha256': sha256_file(a.groups),
                  'labels_sha256': LABEL_SHA, 'upstream_revision': MMF_REVISION,
                  'upstream_sha256': MMF_SHA256, **summarize(grouped['records'], rows, targets, evaluator),
                  'note': 'Previously scored development set; post-hoc subgroup and frozen rule. '
                          'Correlated views and lexical agreement do not establish grounding. '
                          'Cross-view-qualified oracle uses labels and cannot be deployed; '
                          'normalized clusters may include different raw answers. '
                          'The views share the same source image and model; they are not independent visual evidence. '
                          'MMF/EvalAI parity unverified. '
                          'Conditional token totals are hypothetical logical replay cost, not observed wall time; '
                          'the historical experiment generated all view candidates.'}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as out:
        json.dump(result, out, ensure_ascii=False, indent=2); out.write('\n')
    print(json.dumps({'status': 'completed', 'stage': a.stage, 'output': str(a.output)}))


if __name__ == '__main__': main()
