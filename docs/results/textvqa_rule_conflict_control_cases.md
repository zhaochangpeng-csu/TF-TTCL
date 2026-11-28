# TextVQA rule-control: post-hoc case inspection

These examples were selected **after** scoring the 400-item development stream.
They illustrate three outcome patterns; they are not representative samples,
and the three policies have independently evolving histories. Different
answers cannot be causally attributed to any individual rule or replacement.
The scores below use the pinned Meta MMF evaluator on extracted answers;
EvalAI-server parity remains unverified. The three source images were inspected
visually for this casebook, not used to select policies or tune the gate.
Within table cells, `\n` denotes a newline in the original model response.

## Targeted scores higher: ID 20324, sample index 46

**Question:** “what mortgage company is a sponsor?” All ten annotations are
`ameriquest` (one has trailing whitespace). The baseball-field photograph
visibly contains an advertisement reading “AMERIQUEST MORTGAGE COMPANY”.

| Arm | Selected full model output | MMF score |
| --- | --- | ---: |
| No memory | `Reasoning: The image shows a baseball field with advertisements on the walls. One of the advertisements prominently displays the name "AMERIQUEST MORTGAGE COMPANY" along with their logo.\nFinal answer: Ameriquest Mortgage Company` | 0.0 |
| Original memory | `Reasoning: The image shows a baseball stadium with various advertisements on the walls. One of the advertisements prominently displays the logo and name of "AMERIQUEST MORTGAGE COMPANY." This indicates that AMERIQUEST MORTGAGE COMPANY is a sponsor at this baseball game.\n\nFinal answer: Ameriquest Mortgage Company` | 0.0 |
| Targeted | `Reasoning: The image shows a baseball game with advertisements on the outfield walls. One of the advertisements prominently displays the name "AMERIQUEST MORTGAGE COMPANY."\n\nFinal answer: AMERIQUEST` | 1.0 |
| Matched random | `Reasoning: The image shows a baseball stadium with various advertisements on the walls. One of the advertisements prominently displays the logo and name "AMERIQUEST MORTGAGE COMPANY." This indicates that Ameriquest Mortgage Company is a sponsor of the event.\n\nFinal answer: Ameriquest Mortgage Company` | 0.0 |

In the targeted stream the gate replaced four negative rules, including
`negative_34` from sample index 34: “Avoid unnecessary reasoning in
short-answer questions.” It also replaced `negative_39` from index 39:
“**Negative Rule:** Avoid stating the brand name redundantly in the
reasoning.” The latter is an apparent lexical false positive: discouraging
redundancy is not the same as forbidding reasoning. The matched-random stream
replaced one rule, `negative_21` from its own history: “**Avoid unnecessary
elaboration in low-quality answers.**” Separate histories explain why the
replacement counts can differ. Both `AMERIQUEST` and `Ameriquest Mortgage
Company` identify the visible sponsor; the scoring gain alone does not show
better visual understanding.

## Random scores higher: ID 17666, sample index 33

**Question:** “is turbosonic a speaker?” Nine annotations say `yes`, one
`no`. The photo shows the words TURBO SONIC above a display depicting audio
equipment with two speaker-like units; the wording is somewhat ambiguous about
whether the name denotes the entire system or a speaker.

| Arm | Selected full model output | MMF score |
| --- | --- | ---: |
| No memory | `The image shows a poster with the name "TURBO SONIC" prominently displayed, along with images of speakers and audio equipment. The presence of speakers and the name "TURBO SONIC" suggests that this is likely a brand related to audio equipment.\nFinal answer: Yes` | 1.0 |
| Original memory | `Reasoning: The image shows a poster advertising "TURBO SONIC," which features speakers and cassette tapes, suggesting a connection to audio equipment. The term "TURBO SONIC" could be a brand name for a type of speaker system.\n\nFinal answer: Yes` | 1.0 |
| Targeted | `Reasoning: The image shows a poster advertising "TURBO SONIC," which features speakers and cassette tapes, suggesting a connection to audio equipment. However, the term "TURBO SONIC" is used here as a brand name rather than a specific type of speaker.\n\nFinal answer: No` | 0.3 |
| Matched random | `Reasoning: The image shows a poster with the brand "TURBO SONIC" prominently displayed at the top. Below this, there is a depiction of a stereo system with speakers and cassette tapes. The design and text strongly suggest that the speakers are part of the Turbosonic brand.\n\nFinal answer: Yes` | 1.0 |

Targeted replacement included `negative_19` from index 19: “Avoid unnecessary
reasoning when providing a direct temperature measurement.” In the independent
random history, the selected replacement was `negative_16` from index 16:
“**Avoid unnecessary repetition of the album's title on the reasoning step.**”
The answer difference is substantive, but these observations do not establish
that either particular replacement caused it; the image and question also
permit interpretive uncertainty.

## All three memory arms score lower: ID 23133, sample index 23

**Question:** “what is on the board?” Nine annotations say `the pet store`;
one says `a snake, mice, the pet store`. The photographed blackboard visibly
contains “The Pet Store”, as well as “a snake”, “mice”, and drawings, so the
question permits broader descriptions than the dominant annotation string.

| Arm | Selected full model output | MMF score |
| --- | --- | ---: |
| No memory | `Reasoning: The board has writing that includes "The Pet Store" at the top, followed by questions about what a snake eats, with the answer "mice" written below. There are also drawings of snakes and mice.\nFinal answer: The Pet Store` | 1.0 |
| Original memory | `Reasoning: The board has writing that includes "The Pet Store" at the top, followed by a question "a snake what... eat?" and the answer "mice." There are also some drawings of snakes.\n\nFinal answer: The board has writing about pets, specifically mentioning a snake eating mice.` | 0.0 |
| Targeted | `Reasoning: The board has writing related to a lesson about pets. It includes phrases like "The Pet Store," "a snake," "what... eat?" and "mice." These suggest a discussion about what snakes eat.\n\nFinal answer: The board has writing about pets, specifically mentioning snakes and their diet.` | 0.0 |
| Matched random | `Reasoning: The board has writing related to a lesson about pets. It includes phrases like "The Pet Store," "a snake," "what... eat?" and "mice." These suggest a discussion about what snakes eat.\n\nFinal answer: The board has writing about pets, including "The Pet Store," "a snake," "what... eat?" and "mice."` | 0.0 |

Targeted replacement included `negative_10` from index 10: “**Avoid excessive
explanation when the question is straightforward and does not require
detailed reasoning.**” The random stream replaced `negative_19` from its own
index 19: “Avoid unnecessary elaboration in answers.” All three memory
outputs are scored zero, including the random output that explicitly mentions
the dominant annotation; this illustrates the limits of exact short-answer
matching and does not by itself establish a visual recognition error.
