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
