# Train the dense model and its peer together

See the [two-seed measurements](peer_training_results.md) for the
training comparison, the effect of advice and the stopping counts.

The earlier [frozen peer](peer_results.md) had a weaker prediction
than the dense model. This test starts both branches from the same
randomly initialized Sora decoder. The first ten blocks and the
embedding receive gradients from both objectives. The original
eleventh block learns from ordinary next-token loss. The separate
block keeps width 384 and uses 192 feed-forward channels. Its
next-token loss has a coefficient of 0.25.

For each update, run the peer for one, two, four or eight passes.
The earlier prediction comes from half as many passes. At one pass
use the dense draft. Take the lower target loss of the draft and
that earlier prediction as the reference. The raw weight is
`1 + 2 * sigmoid(current_loss - reference_loss)`.
Normalize weights to mean one within the batch. This emphasizes
positions where the peer is still behind. The weights are detached
so the peer cannot improve its objective by worsening the reference.
The uniform control uses the same peer loss without reweighting.

Only the loss and calibration labels use the true next token. Repeating the peer
uses the same block and does not add parameters. Keep the original
dense pilot and all published checkpoints unchanged.

## Reuse a matched dense control

```sh
python -m haru.paired_train --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --control runs/joint-scratch-1337 --output runs/paired-lab/1337 --arm focus
```

Repeat with seed 1338 in all paths. Select uniform for the loss
control. The 100M-token pilot identifies the tokenizer, training data
and original shuffle. Discard its weights before initialization.
Verify the saved [dense scratch control](joint_results.md), training
order, optimizer settings and starting loss. The CPU thread count
can differ. Each run uses 96 updates of two 256-target rows with the
same eight-update warmup and AdamW rate of 0.0008. Rotate through
one, two, four and eight passes. Report the draft and peer losses
separately. The peer costs extra compute at equal token counts.

## Stop when the next pass is unlikely to help

Each checkpoint has a small linear rule. It estimates the gain from
a 25% blend now and at the next allowed depth, both against the draft.
Use only statistics of the current peer and draft predictions. Continue
only when the next estimated gain exceeds both zero and the current
gain. At the limit, or when another pass looks unhelpful, accept the
current blend if its estimated gain is positive. Otherwise keep the
draft. Stop the whole block when all requested positions are done.

One position in a batch can keep the full block running. A count of
requested passes per token does not measure actual speed. The decoder
still runs all earlier blocks. At effort none it skips the peer entirely.

## Fit stopping rules and evaluate the model

```sh
python -m haru.paired_eval --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --control runs/joint-scratch-1337 --output runs/paired-lab/1337 --arm focus
```

Use the next 16 shuffled training rows after the joint run to estimate
gains. Fit a separate ridge regression at each checkpoint. Standardize
its 12 inputs on the calibration rows and use a penalty of 0.01 times
the number of targets. The last rule only decides whether to accept.

Check 64 windows of 256 prediction targets from the first matched
scratch validation sample. Record changes against the independently
trained dense model and against the jointly trained model with advice
disabled. This separates gains during training from gains at inference.
For diagnostics evaluate all depths and replay the stopping decisions.
For generation the decoder can actually exit early.
The primary check compares adaptive loss with dense loss on both seeds.
Keep a change only if it improves mean loss by at least 0.01 on each
seed. These very early checkpoints cannot support a leaderboard claim.

## Inspect a calibrated scratch checkpoint

```sh
python -m haru.paired_generate --run runs/paired-lab/1337/focus --tokenizer runs/haru4-data/clean/tokenizer.json --effort xhigh --adaptive --max-new-tokens 8 --prompt "The sky is"
```

Keep the model, rules and evaluation record together. The loader checks
their hashes and verifies the tokenizer. Use none to inspect this run's
own draft. Use low, medium, high and xhigh for one, two, four and eight
passes. Without the adaptive flag the model uses the fixed 25% blend at
the requested depth. With the flag the selected depth is an upper bound.
These scratch models have seen very little text. Expect poor generation.
