# TextVQA online rule-conflict controls: disjoint development result

The [predeclared protocol](textvqa_rule_conflict_control_protocol.md) ran on
400 new TextVQA train questions and images disjoint from the earlier train
and validation streams. The three independent online streams passed their
label-free audits before scoring, and their model services exited before the
CPU audits. This is one development stream, one order and one model.

| Condition | Meta MMF raw-answer score | Selected outputs missing `Final answer:` |
| --- | ---: | ---: |
| Greedy, no memory | 81.53% | 3/400 |
| Original selector, no memory | 80.90% | 2/400 |
| Original online rules | 70.68% | 157/400 |
| Targeted lexical replacement | 73.03% | 154/400 |
| Matched-random replacement | 72.68% | 129/400 |

Targeted minus original was +2.35 percentage points, paired bootstrap 95% CI
-0.40 to +5.13 pp, paired randomization p=0.100. Targeted minus random was
+0.35 pp, CI -2.33 to +3.00 pp, p=0.812. Thus this experiment does not
establish a benefit specific to the lexical filter. Targeted memory remained
7.88 pp below its no-memory condition, CI -11.78 to -4.13 pp. Single-order
paired intervals are descriptive because online examples share earlier memory.

Random replacement matched the targeted count **within its own evolving
history**, not the targeted stream's history. Accordingly, targeted replaced
1,603 rule instances across 389 questions, versus 1,092 across 387 questions
for matched-random. The three memory conditions' logical token budgets were
within 1.2% of one another, although neutral text is not guaranteed to be
semantically inert. The streams used separate HCU devices, which also limits
causal interpretation.

Scores use the pinned Meta MMF evaluator and the existing raw-answer extractor;
exact parity with the EvalAI server is unverified. The complete statistics,
token costs, gate counts, audit identities and stream segments are in
[the aggregate JSON](textvqa_rule_conflict_control_400_mmf.json). The result
does not justify expanding this lexical gate as the principal method. Further
work should study memory and evidence quality rather than equating this
heuristic with a verified visual or semantic conflict detector.
