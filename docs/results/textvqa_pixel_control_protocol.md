# TextVQA image-view controls: exploratory development protocol

The earlier 5,000-item TextVQA validation run found a small, uncertain
image-only voting improvement, but both photometric views were also re-encoded
as PNG, so the role of file encoding was not isolated. That validation set and
the present 400-item train development stream have already been scored. This
follow-up is an exploratory mechanism check, not an independent confirmation.

Freeze Qwen2.5-VL-7B, the existing TextVQA `Observed/Reasoning/Final answer`
prompt, one greedy answer and two sampled answers per view with the same
question and seeds. No memory, labels, external model, crop, rotation or
flip are used. Five vote arms share the same original-image greedy candidate:

| Arm | First sampled view | Second sampled view |
| --- | --- | --- |
| JPEG | Original JPEG | Original JPEG |
| PNG | Pixel-equivalent RGB PNG | Same PNG |
| Unsharp | Fixed unsharp PNG | Same unsharp PNG |
| Contrast | Fixed contrast PNG | Same contrast PNG |
| Mixed | Unsharp PNG | Contrast PNG |

Use the same original-greedy tie preference as the existing vote code. The
mixed arm reuses the unsharp and contrast candidates; it adds no generation
calls. Primary contrasts are PNG minus JPEG, unsharp minus PNG and contrast
minus PNG; mixed and greedy are secondary references. Every candidate's raw
output, normalized vote answer, exact request, actual token cost and latency
are recorded. For scoring use the raw extracted answer from the selected
candidate under the frozen normalized-vote rule, with the same pinned Meta MMF
evaluator across arms; also report that exact EvalAI parity is unverified.

Verify the source and PNG RGB arrays and dimensions are identical after local
decoding; independently recompute the unsharp and contrast arrays from the
source, record hashes and pixel-change fractions, and retain original image
metadata. Local image equality does not prove the remote inference server's
processor tensors are identical. The image-only comparison is not a clean
estimate of causal visual understanding when output formatting, tokenization,
model sampling or benchmark exact matching also change.

The eight independent HCU shards assign whole questions, not separate
interventions for one question, to devices. Run 20 unscored items first,
then 400 only if audit confirms sources, transformations, sampling, output
selection and trace identities. Both stages are label-blind; all full shards
must finish and pass audit before the isolated target file is opened. Report
paired scores, uncertainty, disagreements, physical/logical token totals and
budget matching. Any promising result requires previously unused questions,
different ordering seeds and another model/dataset before drawing a general
conclusion.

On 2026-11-29 the 20-item smoke completed and passed the label-free audit on
eight HCUs; services were released before audit. All PNGs matched the local
decoded JPEG RGB pixels. No nontrivial EXIF orientation was present; four
images carried ICC profiles. The [smoke audit](textvqa_pixel_control_smoke_audit.json)
records pixel counts, source identities and physical/logical costs. An
additional [local processor probe](textvqa_pixel_control_local_processor_smoke.json)
found equal `pixel_values` and `image_grid_thw` for all 20 JPEG/PNG pairs
after passing PIL RGB inputs to the local pinned processor. This does not
inspect or establish equality in the vLLM server's independent decode path.
