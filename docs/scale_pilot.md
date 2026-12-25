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
