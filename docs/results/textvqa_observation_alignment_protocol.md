# TextVQA observation-to-answer lexical diagnostic

Some post-hoc cases in the completed 400-item image-control development run
showed the relevant text in `Observed` while the final answer differed. This
diagnostic measures how often the final answer is a contiguous lexical span
of the model's own observation. It does not change any prediction, request a
model, verify whether an observation is visually true, or establish causality.
The stream and its labels were previously scored, so all results are
exploratory associations rather than a held-out assessment.

Using only each audited greedy completion, parse exactly one `Observed` section
followed by one `Final answer` line. Apply Unicode NFKC normalization,
case-folding and Unicode alphanumeric tokenization. Categorize, in order:
unparseable output, yes/no answer, purely numeric answer, non-numeric answer
whose token sequence occurs contiguously in the observation, or the remaining
non-numeric answers. These are surface-form categories: answers that require
inference, translation, paraphrase or more context can legitimately be absent.

First re-audit all source image views, requests and votes, verify the original
pre-scoring audit and row hashes, then write category records without opening
targets. Only after re-auditing and checking the saved groups may the separate
label file be opened to summarize count and pinned Meta MMF raw-answer score
per group. No confidence interval or performance difference is evidence of a
causal answer-extraction failure. EvalAI server parity remains unverified;
any subsequent selection policy must be frozen and tested on disjoint data.
