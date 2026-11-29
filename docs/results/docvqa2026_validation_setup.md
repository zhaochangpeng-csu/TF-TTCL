# DocVQA 2026 validation: data and evaluation setup

This is the separate [DocVQA 2026 competition dataset](https://github.com/VLR-CVC/DocVQA2026),
not the classic single-page DocVQA validation benchmark. It includes
multi-page documents and questions spanning eight document domains. The
official validation answers are public and support local development; the
test answers are private. No benchmark score is reported here.

The validation Parquet file was obtained from the organizer's
[ModelScope dataset](https://www.modelscope.cn/datasets/VLR-CVC/DocVQA-2026/summary),
revision `a0df5dc6d1d7b464f958c5d41977804959094a24`. Its SHA-256 is
`cfdcf75a3929881e5ff21f917c314005a6c1727430e8b8662f34dd9f4b82124f`.
It contains 25 documents, 80 questions, and 905 pages; each domain has ten
questions. Eight one-page documents contribute 32 questions across four
domains. Document page counts range from 1 to 181, so a one-page-only smoke
test is a limited subset, not the complete validation benchmark.

The official evaluation script was obtained independently at Git commit
[`f0cc620b040e159380a2d9476608c54b5a774178`](https://github.com/VLR-CVC/DocVQA2026/tree/f0cc620b040e159380a2d9476608c54b5a774178).
Its file SHA-256 is `3081f538386e76a79de27af30de18cee36a48188a0832c3e858359a11d404ea1`
and Git blob is `bb8e5e7541193dd3b98f9727cad754504e39456c`. It is stored
outside this repository together with its isolated dependencies. The
organizer's dataset card identifies the license as `other` and the GitHub
repository does not declare a license; no broader redistribution license is
assumed.

The official `evaluate_docvqa_prediction` evaluates a raw completion and
returns a per-question Boolean. It requires the exact marker `FINAL ANSWER:`;
it applies strict matching for numeric answers and uses its own normalized
text matching for nonnumeric answers. Its mean Boolean result is the local
official accuracy; the existing generic ANLS in this project is not a
substitute. Basic checks of marker, numeric units, versions and text
normalization passed against the downloaded official code. A local scorer
must preserve full model output and join labels only after inference.

Before model runs, export every question and its ordered page list separately
from answers, fix a label-blind subset, and audit the actual processor grid,
tokens and capacity. Preserve all pages; record over-capacity cases as failures
instead of silently dropping pages. Any later page retrieval or resizing is a
separate, explicitly described method. As a public 80-question validation set,
this dataset is suitable for debugging and exploratory task analysis, not by
itself for a statistically persuasive generalization claim.

## Single-page smoke preflight

The fixed label-free smoke selection contains 20 questions, drawn by category
round-robin with question IDs sorted within category. It covers 2 engineering
drawing, 6 infographic, 6 map and 6 science poster questions. Input SHA-256 is
`886abdf980c320e7445576db62760571d449b10168c50e9f3836f9747409b580`;
the fixed selection manifest SHA-256 is
`b90e6172a984523d21fac94db139b22d5f1cc2a26b72fa97d10f05750084061e`.

CPU-only processing with the deployed model's local AutoProcessor succeeded
for all 20 images, with 1,350–16,241 visual tokens. Adding 512 reserved
generation tokens produces no definite overflow of the 32,768 context limit.
This lower-bound check excludes the question and chat template, and does not
prove that the service decodes identically or that requests fit. Processor
report SHA-256 is
`b99b2600139ebdaf71f8535f9e4b355f11f589469d460c0e72776cbfd1acbbfb`.
