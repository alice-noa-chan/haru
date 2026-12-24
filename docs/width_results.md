# Did widening the list improve the predictions?

The [width experiment](width_review.md) compared 16 and 32 guesses
from the last dense block. One installed reviewer gives a total of
**19,359,778 parameters** at either width. Training used the same
65,536 targets, initial weights and four epochs for each reviewer on
each seed. We evaluated two separate slices of 16,384 targets.

## A lower loss was repeatable

The main comparison below gives the change in mean negative log
likelihood (NLL) from each control to the combined 32 reviewer.
Negative values favor combined 32. Numbers in parentheses are
paired standard errors over 128 windows. Split 32 uses the same
context information without the scores from blocks 4, 7 and 10.
Restricted 32 keeps the trained weights and adjusts only the
first 16 guesses.

| Seed | Slice | Against combined 16 | Against split 32 | Against restricted 32 |
| --- | --- | ---: | ---: | ---: |
| 1337 | First | -0.000618 (0.000558) | -0.000203 (0.000328) | -0.000343 (0.000539) |
| 1337 | Repeat | -0.002447 (0.000654) | -0.000518 (0.000368) | -0.002380 (0.000614) |
| 1338 | First | -0.001686 (0.000445) | -0.000104 (0.000295) | -0.000949 (0.000422) |
| 1338 | Repeat | -0.002121 (0.000455) | -0.000486 (0.000337) | -0.001564 (0.000445) |

Widening and adding layer scores both lowered average loss on all
four comparisons. The layer effect was small relative to its paired
standard errors. The two seeds evaluated the same windows, so the
four cells should not be treated as independent replications.

## Which tokens benefited?

The remaining tables give 1337 followed by 1338. Each seed had
32,768 targets. Dense got 11,653 / 11,551 right. Changes below are
relative to dense. See the raw results for [1337](../results/width/trial-1337.json)
and [1338](../results/width/trial-1338.json).

| Policy | NLL change | Net correct | Net correct on first occurrences |
| --- | ---: | ---: | ---: |
| Draft 16 | -0.001136 / -0.001154 | 0 / 0 | 0 / 0 |
| Layers 16 | -0.001387 / -0.001238 | -5 / -20 | -6 / -12 |
| Split 16 | -0.002323 / -0.003526 | -11 / -9 | -134 / -39 |
| Combined 16 | -0.002343 / -0.003306 | -5 / -23 | -123 / -58 |
| Grouped 16 | -0.001243 / -0.002085 | +13 / -16 | -6 / -14 |
| Draft 32 | -0.001401 / -0.001189 | +2 / 0 | +2 / 0 |
| Layers 32 | -0.001666 / -0.001329 | -3 / -22 | -2 / -13 |
| Split 32 | -0.003515 / -0.004915 | -19 / -6 | -130 / -38 |
| Combined 32 | -0.003875 / -0.005210 | +9 / -21 | -117 / -56 |
| Grouped 32 | -0.002417 / -0.003228 | +17 / -26 | +8 / -10 |
| Restricted 32 | -0.002514 / -0.003953 | +10 / -21 | -116 / -56 |

There were 2,130 / 2,158 true tokens ranked 17 through 32. The
combined 32 reviewer reduced their mean NLL by 0.08221 / 0.07071.
Across all positions it picked a token from these ranks just 13 / 3
times. **None of those 16 promotions was correct.** The restricted
control had the same number of fixes as combined 32 on both seeds.
The wider list helped assign probability to the true token without
making it the most likely choice.

## Transfer to public questions

Both samples used the same questions as the earlier value study.
We checked source hashes, answer token counts and dense scores.
Each cell gives the number of correct answers. See the first sample
for [1337](../results/width/public-1337.json) and
[1338](../results/width/public-1338.json) and the second for
[1337](../results/width/replication-1337.json) and
[1338](../results/width/replication-1338.json).

| Policy | First 512 | Other 640 | Total out of 1,152 |
| --- | ---: | ---: | ---: |
| Dense | 167 / 167 | 221 / 229 | 388 / 396 |
| Draft 16 | 168 / 166 | 219 / 225 | 387 / 391 |
| Layers 16 | 167 / 168 | 219 / 228 | 386 / 396 |
| Split 16 | 170 / 165 | 219 / 229 | 389 / 394 |
| Combined 16 | 169 / 165 | 219 / 228 | 388 / 393 |
| Grouped 16 | 166 / 166 | 222 / 230 | 388 / 396 |
| Draft 32 | 168 / 165 | 221 / 227 | 389 / 392 |
| Layers 32 | 168 / 166 | 219 / 227 | 387 / 393 |
| Split 32 | 166 / 162 | 223 / 229 | 389 / 391 |
| Combined 32 | 167 / 162 | 221 / 226 | 388 / 388 |
| Grouped 32 | 167 / 163 | 222 / 230 | 389 / 393 |
| Restricted 32 | 170 / 166 | 220 / 228 | 390 / 394 |

Combined 32 fixed 9 / 7 answers and lost 9 / 15. No wider policy
improved both seeds. Keep dense as the default. We used fresh
English rows for a [direct comparison of the top two](duel.md)
to check whether training for that choice helps.
