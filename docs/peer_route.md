# Decide how much peer computation to request before the first pass

Use the original frozen [peer](peer.md) and its accept-or-keep gate.
The [scratch experiment](peer_training.md) needed an initial pass to
judge the advice. Here the dense draft alone can request zero, one,
two, four or eight passes. The effort setting is an upper bound.
The model can keep its draft even after computing advice.

## Collect training examples

For each seed use 128 original-source training rows starting at
offset 8,160 of the unused pilot shuffle. Add 115 education rows
and 13 June web rows from their training files. Take the first
128 targets in each row. Verify the base, peer, gate and original
tokenizer. Do not change those weights.

```sh
python -m haru.route_data --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --peer runs/peer-lab/1337 --education runs/education-extra --recent runs/recent-2026-25 --output runs/route-1337
```

Set both `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to four.
Repeat with 1338 in all paths. Use a new output folder. The stored
features describe the draft confidence, probability gaps, entropy,
current input token and hidden state change at the final block.
The correct next token is used only to label outcomes. Record
the gated loss at each allowed depth against that same token.
Computing every outcome for research costs more than routing a
single generation request.

## Decision before validation

Fit a linear estimate of the loss reduction from each gated depth
relative to no advice. Use standardized features clipped at five
standard deviations and a ridge penalty of 0.05 per target.
Subtract 0.0002 per requested pass before choosing the best score.
Keep the draft when all scores are nonpositive. For comparison,
also report decisions with no cost penalty.

The primary setting allows up to eight passes. Compare it with
dense and fixed medium, which always runs two peer passes.
Require lower mean loss than dense on both seeds and no more
loss than fixed medium while requesting fewer than two passes per
target on average. Check real execution time separately. Reuse
the [three development panels](fresh_long.md) and reserve different
May hosts for an additional check. Keep the default unchanged
unless the result transfers.

For the separate web panel use the [May preparation command](fresh_long.md#independent-may-web-check)
with `--start-document 256` and a new output file. This offset
counts documents in file order before checking token length.
The previous panel ends at document index 153. Check both lists
of host IDs for disjointness before scoring.

## Fit and bind the router

Run `python -m haru.route_fit --output runs/route-1337` and repeat
for seed 1338. Fit all four gains on each training token. Only
the ten inputs and the five losses are needed for the regression.
The intercept has no penalty. The layer adds 44 parameters. Store
the hashes of the original pilot, tokenizer, recurrent peer, gate
and training examples with its weights.
