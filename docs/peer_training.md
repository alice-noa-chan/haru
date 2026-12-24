# Train the dense model and its peer together

The earlier [frozen peer](peer_results.md) had a weaker prediction
than the dense model. This test starts both branches from the same
randomly initialized Sora decoder. The first ten blocks and the
embedding receive gradients from both objectives. The original
eleventh block learns from ordinary next-token loss. The separate
192-channel block gets a quarter-weighted next-token objective.

For each update, run the peer for one, two, four or eight passes.
The earlier prediction comes from half as many passes. At one pass
use the dense draft. Take the lower target loss of the draft and
that earlier prediction as the reference. Give each token a weight
of one plus twice the sigmoid of its current loss minus its reference
loss. Normalize weights to mean one within the batch. This emphasizes
positions where the peer is still behind. The weights are detached
so the peer cannot improve its objective by worsening the reference.
The uniform control uses the same peer loss without reweighting.

Only training losses see the true next token. Repeating the peer
uses the same block and does not add parameters. Keep the original
dense pilot and all published checkpoints unchanged.
