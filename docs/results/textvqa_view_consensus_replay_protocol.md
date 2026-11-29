# TextVQA fixed-candidate consensus: exploratory replay protocol

The completed [pixel-control experiment](textvqa_pixel_control_400.md) did not
show reliable image-view gains on its 400-item train development stream. Its
labels and several cases have already been examined, so this follow-up is a
post-hoc diagnostic, not a held-out benchmark or a basis for tuning thresholds
against accuracy. It makes no additional model calls and changes no history.

For each audited question use the same seven previously generated candidates,
in this order: original-image greedy, JPEG samples 1 and 2, unsharp samples 1
and 2, contrast samples 1 and 2. Exclude the pixel-equivalent PNG samples from
the seven-candidate comparison so that another encoding of the same decoded
view is not counted as independent visual evidence. Unsharp and contrast are
still correlated, potentially answer-altering views; agreement between them is
not proof of independent evidence or correctness.

Compare four frozen label-free output rules:

* Greedy: use the existing original-image greedy candidate.
* JPEG vote: the existing greedy + two original-image samples and original
  valid-vote/greedy-tie rule.
* Seven-candidate vote: apply the same valid-vote/greedy-tie rule to all seven.
* Cross-view gate: among valid candidates with an answer different from greedy,
  consider an answer only if it appears in at least two of JPEG, unsharp and
  contrast view groups. A valid greedy candidate counts as JPEG support.
  Select by descending number of supporting view groups, then descending vote
  count, then earliest candidate position; otherwise return greedy.

The two seven-candidate rules have the same stored candidate budget. JPEG vote
and greedy use fewer candidates, so a seven-candidate gain over them is not a
budget-matched result. Reuse raw outputs, existing normalization and validity
checks; retain a deterministic selected candidate role so MMF scoring uses
the corresponding raw extracted answer. Log all roles, support groups, fallback
reasons and source hashes. PPL is unavailable for these original view calls;
do not invent confidence or compare them as if log probabilities were recorded.

First regenerate and audit the complete label-free replay from source shards,
including images, traces, samples, views, vote and model identity. Only then
open and verify the separate label file for exploratory MMF soft scoring and
paired intervals. A label-dependent oracle over fixed candidate pools may be
reported solely as an unattainable post-hoc upper-bound diagnostic; it is not
a deployable method or method score. Report both the number and score of
candidate disagreements and the number of correctable greedy items, while
recognizing exact-answer matching and semantically equivalent alternatives.
Account for multiple comparisons and do not infer generalization from this
one previously scored model/data stream. Freeze any promising selection rule
before evaluating it on fresh disjoint data, other models and datasets.
