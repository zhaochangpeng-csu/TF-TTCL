# TextVQA selective observation-alignment gate: exploratory replay

## Question and setup

Can the model's own `Observed` text help select among existing answers when
the greedy answer is absent from that text? This is a **post-hoc exploration**
on the same previously scored 400-item TextVQA training subset as the
[image-control experiment](textvqa_pixel_control_400.md). The labels and
examples had already been inspected, so neither this experiment nor its
intervals establish held-out performance. The [protocol](textvqa_selective_observation_gate_protocol.md)
records the fixed selection and same-budget comparator.

For the 46 questions triggering the lexical rule, the gate considers the
greedy answer and six existing sampled answers across JPEG, unsharp and
contrast views; a different normalized answer must occur in its own
`Observed` section and be represented in at least two view groups. Otherwise
the greedy answer is retained. The comparator applies ordinary seven-answer
voting to exactly the same 46 questions and retains greedy elsewhere. The
gate overwrote greedy on 15 questions; the other 385 retained it. The views
share the image and model and are not independent visual evidence.

| Method | Meta MMF VQA accuracy | Change vs. greedy |
|---|---:|---:|
| Greedy | 75.15% | — |
| Selective alignment gate | 76.225% | +1.075 percentage points |
| Same-trigger, same-candidate vote | 76.475% | +1.325 percentage points |

Gate versus greedy improved 8 and worsened 3 questions; the paired bootstrap
95% interval is [−0.30, +2.525] percentage points, with paired sign
randomization p = 0.1504. Gate versus the matched vote is −0.25 percentage
points, interval [−1.40, +0.90], p = 0.75; 3 questions improved and 4
worsened. The gate does not show an advantage over matched voting. The
scorer uses the pinned Meta MMF raw-answer implementation; parity with the
EvalAI server has not been verified.

The **estimated conditional** prompt/completion token totals are
755,766/25,658 for both the gate and matched vote, versus 447,618/14,665 for
greedy, or approximately 1.69 times the total. This is a logical replay
estimate: the original experiment actually generated all view candidates,
so these figures are not observed adaptive runtime or billing.

The first implementation accidentally permitted an alternative with the same
normalized answer as greedy. It was corrected to match the protocol before
its score output was inspected, and the reported results use the corrected
v2 grouping. The dataset itself had already been scored in earlier work.
Source grouping SHA-256: `86827d76f0c08ca868befca87acdfba6b97f6fff0dbd312eac850c3d4a49bafe`;
the aggregate and reproducibility metadata are in the [score file](textvqa_selective_observation_gate_400_mmf.json).

These outputs are self-reported text, not verified image evidence, and the
answer normalization can group different raw strings. This replay has no
online memory and is not an evaluation of the full TF-TTCL algorithm. Given
the matched result and prior development-set inspection, it does not justify
claiming an improvement or scaling up this gate as a main method.
