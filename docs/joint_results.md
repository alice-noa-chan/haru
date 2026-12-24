# Does training the reviewer with Sora help?

We trained the full 11-block model with a quarter-strength edit from
either block five or the final block. Each reviewer adds 49,152 weights.
A third run trained the original 19,358,528-parameter dense model with
the same starting weights and examples. See the [protocol](joint_review.md)
for commands and the decision rule.

## Continuing the 100M-token pilots

Each run used 48 updates on 24,576 unused targets. All weights could
change. We compared the three models with their original pilot on the
same 32,768 English validation targets. These are 128 windows drawn from
the existing validation split. Lower negative log likelihood (NLL) is
better. The two seeds use the same validation rows.

| Model | NLL, seed 1337 | NLL, seed 1338 | Correct next tokens, 1337 / 1338 |
| --- | ---: | ---: | ---: |
| Original pilot | 3.332017 | 3.343382 | 12,097 / 11,947 |
| Continued dense | 3.330023 | 3.341647 | 12,095 / 11,936 |
| Block five, edit off | 3.330051 | 3.341728 | 12,093 / 11,944 |
| Block five, edit on | 3.330144 | 3.342162 | 12,082 / 11,923 |
| Final block, edit off | 3.330035 | 3.341559 | 12,091 / 11,939 |
| Final block, edit on | 3.330399 | 3.341793 | 12,084 / 11,930 |

All three continued models lowered NLL from the original pilot. Comparing
only with that pilot would give the edit credit for more training. Against
the continued dense control the block-five edit raised loss by 0.000121
and 0.000515. The final edit raised it by 0.000376 and 0.000145.
Neither reduced loss by the required 0.01. The differences are small
relative to the uncertainty across windows. These short runs cannot
establish a general penalty for training a reviewer.

### What happens when we turn on the edit?

These counts compare a trained reviewer with its own unedited prediction.
A fix gains a correct token. A regression loses one.

| Reviewer | Fixes / regressions, 1337 | Fixes / regressions, 1338 |
| --- | ---: | ---: |
| Block five | 41 / 52 | 82 / 103 |
| Final block | 46 / 53 | 60 / 69 |

Both reviewers lost more correct tokens than they gained on both seeds.
The unedited versions also failed to beat the continued dense control
consistently.

### When a fact changes

The earlier 80 English pairs cover color, place, ownership, state and
quantity. Each pair changes the right answer. The original pilots,
continued dense controls and both reviewers with edits on or off all got
both answers right on just **one pair out of 80**.

For seed 1337 the preference shifted in the right direction on 62 pairs
after continuation. For 1338 it did so on 49 pairs. Both values were
identical across all continued models. The original pilots scored 64 and
53. A small shift can leave the model picking the same option both times.
The edits did not change a single choice relative to continued dense.

See the reports for [1337](../results/joint/continue-1337/) and
[1338](../results/joint/continue-1338/). Training records include every
step loss and the hashes of local checkpoints. Evaluation hashes refer
to the original local training records before JSON formatting for Git.
