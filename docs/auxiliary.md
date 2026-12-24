# Train a stronger intermediate prediction

The [pair study](duel_results.md) found no reliable public question
gain from changing a frozen model's guesses. Here we change the
training signal inside Sora. Inference still uses the ordinary
11-block dense decoder with 19,358,528 parameters.

All three runs optimize normal next-token loss plus 0.1 times an
extra cross entropy at block seven. The final normalization and
embedding are reused for the extra projection. Detach their output
weights on that path so its gradients reach the input embedding
and blocks one through seven. The normal prediction still trains
the full model.

| Arm | Extra prediction |
| --- | --- |
| early | Use block seven to predict the next token. |
| revisit | Apply block seven again and refine its residual before making the same prediction. |
| future | Predict the token two positions ahead from the first pass. |

For a sequence of 257 tokens the main loss scores indices 1 through
256. All extra losses score indices 2 through 256. The future arm
uses a prefix one token shorter than the others for each target.

The revisit arm keeps the input to block seven as its anchor.
Compute the original residual and a second residual at the first
output. Add 75% of the first and 25% of the second to the anchor.
Only the extra loss reads this result. The main branch continues
with the first output. An optional evaluation can also feed the
refinement into block eight to test the cost of changing inference.
