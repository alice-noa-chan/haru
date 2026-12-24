# What happens when block seven predicts the next token?

The [matched continuation experiment](auxiliary.md) made the early
prediction more accurate and the final prediction less accurate.
We used two 100M-token Sora pilots. Each arm trained all 19,358,528
parameters for another 48 updates. We verified the control hash,
training order, first loss, optimizer settings and CPU thread count.
The auxiliary branches required extra computation during training.

## Final next-token loss

Each cell gives seed 1337 followed by seed 1338. The first and repeat
slices contain 16,384 targets each. The table gives the change in
mean negative log likelihood (NLL) relative to continued dense on
the same windows. Positive numbers mean worse predictions. Correct
counts are changes over the two slices together.

| Training or inference change | First NLL change | Repeat NLL change | Net correct out of 32,768 |
| --- | ---: | ---: | ---: |
| Predict early | +0.042931 / +0.032592 | +0.041163 / +0.034236 | -150 / -150 |
| Revisit block seven | +0.042838 / +0.032567 | +0.041104 / +0.034224 | -147 / -145 |
| Predict two tokens ahead | +0.038071 / +0.029032 | +0.036003 / +0.031437 | -125 / -113 |
| Also inject the revisit at inference | +0.044398 / +0.034713 | +0.042525 / +0.036097 | -172 / -155 |

Dense had mean NLL 3.397429 / 3.408803 and got 11,905 / 11,824
targets right across the two slices. None of the extra losses at
weight 0.1 met the planned improvement of 0.01. Repeating the
block during training reduced final loss by only 0.000076 / 0.000019
relative to early prediction. Feeding that refinement into the
remaining blocks at inference increased loss by 0.001491 / 0.002010
relative to the same checkpoint's ordinary output.

## Intermediate prediction

We applied the same final normalization and tied embedding to the
output of block seven. All rows below use next-token labels. The
future arm trained its extra branch on two-step predictions.

| Model | Block seven NLL | Correct next tokens |
| --- | ---: | ---: |
| Continued dense | 8.089363 / 8.127376 | 5,259 / 4,887 |
| Predict early | 6.430069 / 6.454301 | 6,046 / 5,974 |
| Revisit, first pass | 6.429679 / 6.453295 | 6,048 / 5,975 |
| Revisit, refined state | 6.433497 / 6.462422 | 6,046 / 5,947 |
| Predict two tokens ahead | 6.472765 / 6.509964 | 5,979 / 5,854 |

Early prediction gained 787 / 1,087 correct intermediate guesses
and lost 150 final answers on each seed. This makes the early
prediction an unreliable proxy for final quality in this setup.
A short continuation cannot tell us what would happen if the
objective were used from the start of pretraining.

See the [first evaluation](../results/auxiliary/english-1337.json)
and [second evaluation](../results/auxiliary/english-1338.json).
Training histories include the unweighted main and extra losses
at each step. The files cover early
([1337](../results/auxiliary/early-1337.json), [1338](../results/auxiliary/early-1338.json)),
revisit ([1337](../results/auxiliary/revisit-1337.json), [1338](../results/auxiliary/revisit-1338.json))
and future ([1337](../results/auxiliary/future-1337.json), [1338](../results/auxiliary/future-1338.json)).

## Lower-weight follow-up

After seeing the final loss increase, we lowered the coefficient
from 0.1 to 0.001 for early prediction. The two new runs used the
same 48 updates. The [training histories for 1337](../results/auxiliary/early_001-1337.json)
and [1338](../results/auxiliary/early_001-1338.json) record the lower
weight. We evaluated every checkpoint on another 64 original validation
windows and on the first window from each of 64 separate hosts in
the [June 2026 sample](recent_data.md). Each sample has 16,384 targets.
No model trained on the June text.

| Policy | Pilot NLL change | June NLL change | Pilot net correct | June net correct |
| --- | ---: | ---: | ---: | ---: |
| Early, 0.1 | +0.038359 / +0.030732 | +0.027241 / +0.025953 | -47 / -90 | -91 / -72 |
| Revisit, 0.1 | +0.038280 / +0.030811 | +0.027122 / +0.025985 | -50 / -91 | -94 / -77 |
| Future, 0.1 | +0.033532 / +0.027850 | +0.023479 / +0.022875 | -41 / -90 | -73 / -61 |
| Early, 0.001 | +0.000060 / +0.000021 | -0.000101 / -0.000090 | +1 / -2 | -3 / 0 |

The smaller coefficient removed most of the loss penalty. Its
paired standard errors were 0.000052 / 0.000045 on the original
source and 0.000050 / 0.000039 on June text. The small June loss
gain produced no extra correct tokens on either seed. The primary
0.01 threshold was missed again. We kept the public comparison
limited to the original arms. See [1337](../results/auxiliary/transfer-1337.json)
and [1338](../results/auxiliary/transfer-1338.json).

## Transfer to public questions

We used the same 640 questions and the additional 512 questions
as earlier experiments. These are development checks. Repeated use
can bias model selection. The two columns in each cell are seeds
1337 and 1338. Changes are relative to the matched dense continuation.

| Model | Correct of 640 | Correct of 512 | Correct of 1,152 | Changed choices | Net correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 222 / 228 | 167 / 169 | 389 / 397 | 0 / 0 | 0 / 0 |
| Early | 224 / 230 | 165 / 170 | 389 / 400 | 66 / 57 | 0 / +3 |
| Revisit | 222 / 230 | 165 / 170 | 387 / 400 | 66 / 57 | -2 / +3 |
| Future | 219 / 225 | 164 / 169 | 383 / 394 | 61 / 60 | -6 / -3 |

On the first 640 questions early prediction fixed 13 errors and
lost 11 correct answers on each seed. The extra 512 erased that
small gain on seed 1337. See the first set for
[1337](../results/auxiliary/public-1337.json) and
[1338](../results/auxiliary/public-1338.json) and the second set for
[1337](../results/auxiliary/additional-1337.json) and
[1338](../results/auxiliary/additional-1338.json).

Keep the dense default. The stronger auxiliary losses hurt final
language modeling on both seeds. The lighter loss had a tiny and
mixed effect. This short continuation cannot predict the results
of training from scratch or a leaderboard rank.
