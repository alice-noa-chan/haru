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
