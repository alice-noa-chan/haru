# Does context review help ordinary English?

The [experiment](context_review.md) used the same two frozen Sora
pilots as the [route tests](link_results.md). Each pilot had seen
100M tokens. We trained five small heads per pilot on unused English
training rows. With any one head, the model has **19,358,817 parameters**.
The primary head compares similar contexts at blocks 5 and 11 and
checks exact matches. We call it **both** below.

## Predicting real English text

Each cell gives results for base seeds 1337 and 1338, in that order.
A negative change in mean negative log likelihood (NLL) is better.
Both samples have 256 windows. See the [first seed](../results/context/english-1337.json)
and [second seed](../results/context/english-1338.json) for the full
breakdown and training records.

| Reviewer | NLL change on 32,768 targets | NLL change on 65,536 targets |
| --- | ---: | ---: |
| Exact matches and draft statistics | -0.01108 / -0.01222 | -0.02000 / -0.02211 |
| Add block 5 | -0.01213 / -0.01326 | -0.02140 / -0.02378 |
| Add block 11 | -0.01661 / -0.01733 | -0.02815 / -0.03157 |
| Add both blocks | -0.01683 / -0.01752 | -0.02840 / -0.03179 |
| Both blocks without exact matches | -0.01661 / -0.01672 | -0.02594 / -0.02949 |

Block 11 supplied most of the improvement over exact matching.
Adding block 5 to block 11 lowered mean NLL by less than 0.0003 in
all four comparisons. This small gap alone cannot establish that a
second layer is necessary.

On the shorter sample the both head fixed 180 / 176 predictions and
lost 136 / 136. On the longer sample it fixed 699 / 604 and lost
528 / 421. It improved mean loss on 201 / 206 of the 256 longer windows.
The paired standard errors on that sample were 0.00266 / 0.00296.

The gain was concentrated in 26,500 targets that appeared after an
earlier token in the prefix. Their NLL fell by 0.16402 / 0.17429.
On the other 39,036 targets, NLL rose by 0.06367 / 0.06495.
The head lost 198 / 216 correct predictions there and fixed zero.
It can assign extra probability only to a token it has already seen.

## Search distance on identical windows

These results use another 128 windows of 256 predictions. The dense
model sees the full context at every effort. Only the reviewer's search
range changes. See [1337](../results/context/effort-1337.json) and
[1338](../results/context/effort-1338.json).

| Effort | Earlier positions | NLL change | Net correct out of 32,768 |
| --- | ---: | ---: | ---: |
| None | 0 | 0 / 0 | 0 / 0 |
| Low | 16 | -0.00311 / -0.00367 | +16 / +6 |
| Medium | 64 | -0.01652 / -0.01914 | +25 / +51 |
| High | 128 | -0.02042 / -0.02460 | +48 / +55 |
| Xhigh | All visible | -0.02124 / -0.02571 | +44 / +58 |

Wider searches kept improving mean loss here. Top prediction accuracy
did not increase at every step. The extra search has no learned
reasoning loop and cannot establish multi-step reasoning ability.

## Greedy generation

We took 32 fresh prefixes of 48 tokens. Each continuation ran for 32
tokens. We counted each four-token sequence after its first appearance
in that continuation. This gives 928 opportunities per seed. See the
paired counts for [1337](../results/context/generation-1337.json) and
[1338](../results/context/generation-1338.json).

| Suggestion source | Repeated sequences | Prompts with more repeats than dense | Prompts with fewer |
| --- | ---: | ---: | ---: |
| Dense | 185 / 106 | 0 / 0 | 0 / 0 |
| Prompt and generated text | 319 / 272 | 18 / 20 | 5 / 4 |
| Prompt only | 221 / 118 | 10 / 11 | 7 / 9 |

Allowing suggestions from the continuation made repetition worse.
After seeing this result we repeated the same prompts with the source
limited to the original prompt. This reduced the excess repetition
on both seeds. The CLI now applies this limit whenever a context head
is enabled. Dense decoding still repeated less on both seeds.
These 32 prompts cannot establish the size of the effect in general.

## Predicting the rest of a passage

On another 256 validation rows, use 128 prompt tokens and score the
next 128 real tokens. At each step both methods see the correct text
so far. The source of suggestions is the only difference. The dense
model got 12,035 / 12,027 of 32,768 tokens right. See
[1337](../results/context/continuation-1337.json) and
[1338](../results/context/continuation-1338.json).

| Source at xhigh | NLL change | Fixes | Regressions | Net correct |
| --- | ---: | ---: | ---: | ---: |
| Entire visible prefix | -0.03205 / -0.03701 | 417 / 385 | 389 / 286 | +28 / +99 |
| Original prompt | -0.02317 / -0.02643 | 343 / 290 | 297 / 219 | +46 / +71 |

Prompt-only review retained a loss benefit on both seeds. It reduced
both fixes and regressions. These figures measure next-token prediction
when given the real preceding text. The greedy repetition test above
uses the model's own continuation.

## Public validation questions

We used the same local English validation samples as the
[previous review trials](intervention_results.md). Each sample covers
ARC Easy, ARC Challenge, PIQA and HellaSwag. The two samples have
no questions in common. Both seeds see the same questions. We checked
the file hashes, answer token counts and dense scores against the
earlier reports. The first experiment allowed suggestions from earlier
answer tokens. The follow-up used only words from the question.

| Head and suggestion source | First 640 correct | Separate 512 correct | Total out of 1,152 |
| --- | ---: | ---: | ---: |
| Dense | 221 / 229 | 167 / 167 | 388 / 396 |
| Both, entire prefix | 222 / 231 | 166 / 165 | 388 / 396 |
| Both, prompt only | 221 / 233 | 168 / 166 | 389 / 399 |
| Lexical, prompt only | 223 / 231 | 169 / 166 | 392 / 397 |
| Middle, prompt only | 224 / 232 | 169 / 165 | 393 / 397 |
| Last, prompt only | 220 / 233 | 168 / 166 | 388 / 399 |
| States, prompt only | 222 / 231 | 168 / 164 | 390 / 395 |
| Both at quarter strength, prompt only | 222 / 231 | 167 / 167 | 389 / 398 |

The primary unrestricted head lost its initial gain on the separate
sample. Prompt-only review with both blocks fixed 7 / 14 and lost
6 / 11 answers across both samples. Its net changes on the separate
sample were +1 / -1. The small pooled gains are exploratory. We reused
these samples across multiple experiments and tested several variants.

See unrestricted reports for [1337](../results/context/questions-1337.json)
and [1338](../results/context/questions-1338.json) and prompt-only reports
for [1337](../results/context/prompt-questions-1337.json) and
[1338](../results/context/prompt-questions-1338.json).

Keep dense decoding as the default. The context head helps predict
repeated words in ordinary text, but it still increases repetition
during generation. These samples give no leaderboard rank.
