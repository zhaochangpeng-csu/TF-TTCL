# TextVQA image encoding and photometric controls: development result

The [frozen protocol](textvqa_pixel_control_protocol.md) ran on 400 TextVQA
train questions and images already scored in earlier rule experiments. The
20-item unscored smoke and all 400 sharded outputs passed image, request,
sampling and vote audits before offline scoring; all eight model services
exited and released their HCU memory. These are exploratory results, not an
independent validation set.

| Condition | Meta MMF raw-answer score |
| --- | ---: |
| Original-image greedy | 75.15% |
| JPEG vote | 76.40% |
| Pixel-equivalent PNG vote | 76.65% |
| Unsharp vote | 76.43% |
| Contrast vote | 75.60% |
| Mixed unsharp/contrast vote | 75.65% |

All vote conditions share the same original-image greedy candidate and use
two matched-seed sampled candidates. PNG minus JPEG was +0.25 percentage
points (one item scored higher and none lower; two-sided randomization p=1.0).
Unsharp minus PNG was -0.23 pp, paired bootstrap 95% CI -1.93 to +1.45 pp;
contrast minus PNG was -1.05 pp, CI -2.58 to +0.38 pp. No primary comparison
establishes an improvement. The earlier validation signal therefore has not
been confirmed by this small, previously examined development stream.

The local JPEG and PNG decoded RGB pixels were equal for all 400 images.
None had a nontrivial EXIF orientation; 132 carried ICC profiles. The PNG
conversion and server decoding can still differ in metadata handling, and
only the first 20 pairs were additionally checked using the local processor;
vLLM server tensors were not inspected. All vote-arm logical token budgets
were within 0.03% of the JPEG arm; the full run stored 3,600 unique model
requests. Scores use the pinned Meta MMF evaluator on raw extracted selected
answers; EvalAI server parity is unverified.

This experiment uses the earlier `Observed/Reasoning/Final answer` prompt,
not the short-final prompt in the separate rule-memory experiment, so their
greedy scores should not be treated as a controlled method comparison. The
full intervals, normalized-answer sensitivity analysis, token costs and image
audit are in [the aggregate result](textvqa_pixel_control_400_mmf.json).
