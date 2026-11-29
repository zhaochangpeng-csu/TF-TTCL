# TextVQA candidate selection and observation diagnostics

These are post-hoc, label-isolated analyses of the 400-item development stream
from the [pixel-control experiment](textvqa_pixel_control_400.md). The full
source images, model requests and vote traces were re-audited. Selection and
grouping were fixed without reading targets; the isolated labels were opened
only afterward. The data had already been scored in earlier experiments, so
the results are exploratory and do not establish generalization.

## Fixed-candidate selection

| Rule | Meta MMF raw-answer score |
| --- | ---: |
| Original-image greedy | 75.15% |
| Three-candidate JPEG vote | 76.40% |
| Seven-candidate vote | 76.43% |
| Seven-candidate cross-view gate | 74.00% |

The seven-candidate methods share greedy plus two JPEG, two unsharp and two
contrast candidates. Pixel-equivalent PNG duplicates are excluded from the
cross-view support count. The frozen gate overrides greedy when an alternative
is supported by at least two view groups, with view count, vote count and
first occurrence used for ranking. It changed greedy's answer on 106/400
items. Compared with the seven-candidate vote, the gate lost 2.43 pp (paired
bootstrap 95% CI -5.05 to +0.15 pp; 13 items improved, 26 worsened). This is
not evidence of a successful gate. The seven-candidate vote did not establish
an advantage over JPEG voting; it uses more than twice its logical token
budget, so that comparison is not cost matched.

A label-dependent oracle over the seven already generated candidates reached
85.55% and exceeded greedy on 49/400 items. This oracle uses target answers
and is **not deployable**; it describes available candidate headroom, not a
method result. Similar-looking answers, scoring normalization and potentially
non-faithful photometric views limit its interpretation. See the
[aggregate selection result](textvqa_view_consensus_replay_400_mmf.json) and
[the frozen replay protocol](textvqa_view_consensus_replay_protocol.md).

## Observation-to-final-answer surface form

The independent [lexical diagnostic](textvqa_observation_alignment_protocol.md)
checks whether a non-numeric, non-yes/no greedy answer occurs as a contiguous
case-folded token sequence in the model's own `Observed` text. It does not
inspect whether the observation is actually supported by the image.

| Greedy output group | Items | Mean Meta MMF score |
| --- | ---: | ---: |
| Answer occurs in `Observed` | 285 | 76.67% |
| Answer does not occur in `Observed` | 46 | 48.70% |
| Numeric answer | 54 | 83.52% |
| Yes/no answer | 15 | 97.33% |

These groups contain different question types and are not randomized or
matched. Translation, inference, paraphrase and equivalent answers may
legitimately be absent from `Observed`; the lower score is an association,
not proof that absence caused an error or that the observation was correct.
The [aggregate grouping result](textvqa_observation_alignment_400_mmf.json)
contains source hashes and metric provenance. Both analyses use pinned Meta
MMF raw-answer scoring; exact EvalAI server parity remains unverified.
