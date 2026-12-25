# Matched Korean decoder pilots

All arms use the same 16,384-entry Korean story vocabulary and a
2,048-token context. The 100M arm is the named Haru study. The
20M and 50M arms are comparison shapes. In particular, the small
arm differs from the historical 8,192-entry release candidate.

The control uses multi-head attention, full rotary positions, RMS
pre-normalization, a two-layer GELU network and tied embeddings. Haru
uses grouped queries, partial rotary positions, head gates, query and
key normalization and SwiGLU. Both small arms use width 320, ten heads
and 13 layers. The control feed-forward width of 1,045 matches the
number of linear projection weights exactly. Attention score dimensions
are also equal. Haru has 832 extra normalization parameters. Activation
costs and memory traffic still differ. This measures the combined
design and cannot identify the effect of a single component.

Run `python -m checks.scale_data runs/scale/1337.json --seed 1337`
and repeat with seed 1338. Each file contains reversible token IDs.
Keep it private. We skip a prefix of each training file and draw one
65-token window per eligible document. The first 64 tokens predict
the last 64. This favors longer documents. We never concatenate
documents or add a false end token. Fixed validation rows are selected
first. Exact repeated windows, the four new prompts and obvious contact
details are excluded. This simple screen cannot detect every personal
detail. The test split stays closed.

Each update uses four windows. The books arm replaces the fourth
story with a textbook window. The mixed arm also replaces the third
with a rule example. All arms use the same validation windows.
