# Selective observation-alignment replay: exploratory protocol

This post-hoc diagnostic uses the previously scored 400-item TextVQA image
control stream. It was motivated by the exploratory finding that some greedy
answers are absent as contiguous words from the model's own `Observed` text.
The stream, its labels and examples have already been examined; this is not a
held-out or confirmatory evaluation, and observed text is not verified image
evidence.

Apply the frozen [lexical grouping](textvqa_observation_alignment_protocol.md)
to each greedy completion without using targets. Trigger only when the
non-numeric, non-yes/no answer is not a contiguous normalized token sequence
in its own parsed `Observed` section. All other cases retain greedy. For each
triggered question, use the already generated greedy plus two JPEG, two
unsharp and two contrast candidates. A candidate is eligible only when its
own non-numeric, non-yes/no final answer is a contiguous lexical span in its
own `Observed` section and its original output-format check passed. An
alternative answer must be supported by valid eligible candidates in at least
two of the three view groups and must differ from the greedy answer under the
project's normalization. This normalization can merge different raw strings;
such merging is not proof of semantic equivalence. Choose by descending view count, descending
eligible candidate count, then first occurrence; if no alternative qualifies,
retain greedy. Views are correlated and their transforms can change answers.

Compare against greedy and against a **same-trigger, same-seven-candidate
budget** baseline: apply the existing seven-candidate vote only on exactly
the same triggered questions and retain greedy elsewhere. Report the actual
conditional logical cost: greedy on every item plus the six stored sampled
candidates only on triggered items. These are simulated costs from stored
responses, not the runtime or physical bill of a new adaptive model service.

First build and verify the selection and fixed source row hashes without
reading targets; then recompute the selection and audit before opening the
isolated labels for pinned Meta MMF raw-answer scoring and paired intervals.
An oracle that uses labels to select any cross-view-qualified candidate is an unattainable
post-hoc upper bound, not a deployable method. Selection rules and the subgroup
were motivated by previously inspected outcomes, so no nominal p-value or
point gain is confirmatory; a fresh disjoint stream, matched budgets and
additional models/datasets would be required before a substantive claim.
