# A width-controlled normalization study

[Kim et al.](https://arxiv.org/html/2502.02732v3#S4.T1) found gains from
normalizing both sides of residual branches in models with 400M to 3.2B
non-embedding parameters. Haru already applies RMSNorm to the input of
each branch. The separate `PeriDecoder` adds RMSNorm to the input embeddings,
the attention output projection and the feed-forward down projection.
It keeps the residual stream unchanged between additions. The tied embedding
matrix still supplies the output vocabulary weights.

This is a from-scratch research path. It has extra state and uses a different
parameter layout. Use the original decoder to open existing Haru checkpoints.

## Results from 44 short runs

The [paired summary](../results/haru_peri_scaling.json) covers 22 comparisons.
PeriDecoder ended with lower validation loss in 21. Each row below shows
the lowest two-seed average for each decoder among the rates tested at
that width. Lower is better. Only width 128 received the two extra rates.

| Width | Approximate parameters | Original loss | Original rate | Peri loss | Peri rate |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 2.09M | 7.5846 | 0.0016 | 7.5722 | 0.0032 |
| 256 | 6.24M | 7.5081 | 0.0008 | 7.4515 | 0.0008 |
| 384 | 12.47M | 7.5875 | 0.0004 | 7.4349 | 0.0008 |

The lowest original loss at width 384 was at the lower boundary. A smaller
rate could help. The two seeds at 0.0008 also differed sharply for this
baseline. Every one of the 1,408 updates triggered gradient clipping.
The next stability trial should vary the clipping threshold and duration
before attributing the difference to normalization. The same validation
set guided the follow-up and the rate selection. There is no final test
score or evidence of billion-scale performance here.

## Run the study

```powershell
python -m checks.peri_scaling --output runs/peri-scaling/trial.json
python -m checks.peri_scaling --follow-up --output runs/peri-scaling/follow.json
python -m checks.peri_summary runs/peri-scaling/trial.json runs/peri-scaling/follow.json --output results/haru_peri_scaling.json
```

The study fixes six layers, 32 channels per head, two query heads per
key/value head, 8,192 vocabulary entries and 64 next-token targets per row.
Increasing width from 128 to 256 doubles the number of heads and the
feed-forward width. Both decoders start with identical projections within
each seed and width. They see identical batches within each seed. Every
step uses 128 real targets. The default 32 steps give only 4,096 targets.

We compare two seeds and three peak learning rates with four warmup steps.
All runs use AdamW, gradient clipping at 1.0 and equal amounts of Korean
story, textbook, wiki and web text. The metric averages the four validation
losses in nats per token. The study records the midpoint, endpoint, clipping
count and nonfinite runs. This is an early training check. It does not
estimate quality after pretraining. The learning rates probe sensitivity
and do not implement a full hyperparameter transfer recipe.

The first sweep put the width 128 minimum at the top of the initial range.
The follow-up tests two higher rates at width 128 and repeats the original
grid at width 384. These are exploratory runs on the same splits.
The summary checks that every seed kept its exact token stream, that each
run reached the target budget or reported a failure, and that all 44
scheduled runs appear exactly once. It keeps each seed's endpoint and
flags failed settings instead of averaging only the successful seeds.
Use fresh output paths when reproducing the experiment.

## Future shapes

The shape check starts from the actual Large configuration. It keeps the
14 layers, 16,384 vocabulary entries, 64 channels per head and three query
heads per key/value head while scaling width. Meta tensors verify counts
without allocating the model weights. These are comparison shapes only.
They do not establish GPU memory requirements, speed or a good depth for
a production model.

| Width | Query heads | KV heads | Original parameters | With extra norms |
| ---: | ---: | ---: | ---: | ---: |
| 768 | 12 | 4 | 98,752,000 | 98,774,272 |
| 1,536 | 24 | 8 | 369,792,256 | 369,836,800 |
| 3,072 | 48 | 16 | 1,428,742,912 | 1,428,832,000 |
| 6,144 | 96 | 32 | 5,614,124,800 | 5,614,302,976 |
