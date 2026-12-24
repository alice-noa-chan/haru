# Joint training with a vocabulary reviewer

The [frozen reviewer](intervention_results.md) often assigned more probability
to the answer at quarter strength. Here the correction can also change how
the dense blocks learn. Keep all eleven Sora blocks and the tied embedding.
Add a rank-64 projection fed from block five or the final normalized state.
Both versions have 19,407,680 parameters. They start with zero correction.

Training uses the corrected next-token loss. We add one quarter of the
bounded correction before the vocabulary projection. This needs only one
output projection per training step. At evaluation, compare the corrected
output with the unedited output from the same weights and with a separately
trained dense control. The first comparison measures the immediate effect
of the edit. The second includes any change to what the backbone learned.
The default Sora model and its checkpoints stay unchanged.
