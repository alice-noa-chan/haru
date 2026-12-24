# Can a second final block improve a frozen Sora pilot?

Run the first ten dense blocks once. Block 11 produces the original
draft. A separate causal block receives the same input and makes its
own prediction over all 8,192 tokens. It shares the frozen embedding.
It never reads the draft or receives a list of candidate answers.

Initialize the peer from the last block. Copy attention and normalization
weights. Keep the 192 feed-forward channels with the largest output
column norms. Copy the corresponding gate and value rows together.
Train the copy independently with ordinary next-token loss. The pilot
gives the initial weights. It does not provide teacher targets.

Reuse the same peer block for each refinement. Before repeating, average
the previous result with the original input to limit residual growth.
Use the existing causal SDPA path. Only the final peer prediction needs
a vocabulary projection when running one effort at inference.

Compare a single-pass control and a model trained at one, two, four
and eight passes. Both see the same tokens in the same order. More
passes cost extra computation. Compare the two heads at one pass to
separate the training schedule from extra inference work. The main
question is whether two passes plus a learned decision beat the original
draft on English words absent from the visible prefix. Check all tokens,
public questions and generation separately before changing defaults.
