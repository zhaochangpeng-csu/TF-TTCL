# TextVQA pixel-control: post-hoc case inspection

These four cases were selected **after scoring** the 400-item development
stream and are not representative or independent evidence of improvement.
The source images were visually inspected for this report. Scores use the
pinned Meta MMF evaluator on each selected raw answer; EvalAI-server parity is
unverified. All five arms use the same original-image greedy candidate.

Across 400 items the selected raw-answer strings differed on 4 PNG–JPEG,
17 unsharp–PNG, 15 contrast–PNG and 19 mixed–JPEG comparisons. Score changes
were respectively 1/0, 7/8, 4/8 and 6/9 improved/worsened. Raw-string
differences may include capitalization, punctuation or synonymous wording;
score changes alone do not establish improved visual understanding.

## PNG and JPEG differ: ID 2441

**Question:** “what is the title of the top left book?” All ten annotations
say `the uplift war`. The image contains rows of books; the top-left cover
visibly has David Brin's name and a partially small/obscured title. JPEG and
PNG decode to the same locally checked RGB pixels; this source has no ICC
profile or EXIF orientation. Server-side decoder/tensor equality is unknown.

| Candidate | Complete output |
| --- | --- |
| Shared JPEG greedy | `Observed: DAVID BRIN THE UPLIFT WAR\nReasoning: The title is clearly visible on the top left book.\nFinal answer: THE UPLIFT WAR` |
| JPEG seed 37120 | `Observed: David Brin TH'UPLIFT WAR\nReasoning: The title is clearly printed on the book cover.\nFinal answer: TH'UPLIFT WAR` |
| JPEG seed 37121 | `Observed: TH'UPLIFT WAR\nReasoning: This is the title of the top left book.\nFinal answer: TH'UPLIFT WAR` |
| PNG seed 37120 | `Observed: David Brin: The Uplift War\n\nReasoning: The title of the top left book is clearly visible.\n\nFinal answer: The Uplift War` |
| PNG seed 37121 | `Observed: TH'UPLIFT WAR\nReasoning: This is the title of the top left book.\nFinal answer: TH'UPLIFT WAR` |

JPEG's two sampled candidates vote for `TH'UPLIFT WAR` (score 0); PNG has a
two-to-one vote for `THE UPLIFT WAR` after normalization (score 1), selecting
the shared greedy response. This is the sole score-changing PNG–JPEG item,
not simply a raw spelling difference in the same chosen answer. Identical
seeds and local decoded pixels did not force identical generated text; the
source of that variation has not been established.

## Different response despite visible evidence: ID 3433

**Question:** “what is the first bold words?” Eight annotations are `the
kanter model`, one is `the kanter mode`, one is `the`. The photographed page
is sideways and has the bold heading “The Kanter Model”. Both selected outputs
include that heading in `Observed`:

* JPEG/PNG (score 0): `Observed: The Kanter Model\nReasoning: The text discusses Beth Kanter's entrepreneurial approach to fund-raising.\nFinal answer: Beth Kanter`
* Contrast (score 1): `Observed: The Kanter Model\n\nReasoning: The text discusses Beth Kanter's entrepreneurial approach to fundraising.\n\nFinal answer: The Kanter Model`
* Unsharp/mixed (score 1): `Observed: The Kanter Model\n\nReasoning: The document discusses Beth Kanter's entrepreneurial approach to fundraising.\n\nFinal answer: The Kanter Model`

The unsuccessful output already read the relevant heading, so this case does
not isolate improvement in visual recognition; the answer selection or sampled
reasoning also changed.

## Answer granularity: ID 7086

**Question:** “what brand of beer?” The bottle shows `FIRESTONE WALKER` and
`805`; annotations include `firestone walker`, `805`, and `firestone walker
brewing company`.

* JPEG/PNG/contrast (score 0): `Observed: Firestone Walker Brewing Company 805\nReasoning: The label on the bottle clearly states the brand and name.\nFinal answer: Firestone Walker Brewing Company 805`
* Unsharp/mixed (score 1): `Observed: Firestone Walker 805\nReasoning: The label on the beer bottle indicates the brand and type.\nFinal answer: Firestone Walker`

The longer answer contains the brand and product. The exact-match score
prefers the shorter annotation; this is not by itself evidence of better OCR.

## Incomplete answer after augmentation: ID 33060

**Question:** “why is this person so concerned with children eating?” The
photo shows a shirt with “EVERY CHILD DESERVES TO EAT”; annotations are mixed,
including variants of that phrase and `unanswerable`.

* JPEG/PNG (score 0.9): `Observed: The woman is wearing a t-shirt that says "EVERY CHILD DESERVES TO EAT".\nReasoning: The t-shirt message suggests concern for child nutrition and access to food.\nFinal answer: EVERY CHILD DESERVES TO EAT`
* Unsharp/mixed (score 0): `Observed: The woman is wearing a t-shirt that says "EVERY CHILD DESERVES TO EAT".\nReasoning: The t-shirt message suggests concern for child nutrition and access to food.\nFinal answer: To eat`
* Contrast (score 0): `Observed: The t-shirt says "Every Child Deserves to Eat."\nReasoning: The person is likely advocating for child nutrition and access to food.\nFinal answer: To eat.`

All selected completions state the relevant shirt text in `Observed`, yet the
augmented answers discard the reason. The data annotations themselves also
reflect ambiguity, so the selected cases should be read alongside the full
aggregate and later unseen-stream experiments.
