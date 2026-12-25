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

Run `python -m checks.scale_trial --model 20m --data runs/scale/1337.json
--output runs/scale/20m-1337.json`. Use transformer, 50m or 100m for
the other sizes. Compare --mix books and --mix mixed at 20m. Each run
starts fresh with AdamW, four warmup steps, peak rate 0.0008 and norm
clipping at one. GPU training uses BF16 autocast. Evaluation uses
float32. Report loss in nats per target at the start, midpoint and end.
The seen loss covers the first eight windows. Only the final weights
answer the 48 reversal pairs and continue four new situations greedily.
Review each completion for a coherent action, satisfaction of the
constraints and a distinct useful idea. Count repeated four-grams
separately. No overlap score can establish human creativity.

For a longer GPU comparison use `checks.scale_gpu` with the screened
Haru pilot and the same arguments as the 100M run. The training loop
accepts an in-process study object only for fresh pilot data. Each
comparison has its own checkpoint identity. The control accepts the
dense bypass flag because it has no optional review path.

`python -m checks.gpu_questions prepare runs/scale/questions.json --profile haru_large`
encodes the reversal prompts, answer options and four open questions.
Use the score action with an output file, that question file and the
run directories. Score final weights in float32. Bring back the JSON
and run the decode action with an output path and the raw result.
Use `--profile haru_large` to decode these historical study reports.
The default Haru vocabulary uses different token IDs.
