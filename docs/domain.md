# A controlled topic and ordering study

The earlier [small replay test](pilot_results.md) changed the last two
blocks only. Here we update all eleven blocks of both existing 100M-token
pilots. We want to know whether changing a fraction of the data improves
science or everyday reasoning without hurting general text.

## Make the row plans locally

```sh
python -m haru.domain_plan --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output plan-1337.json
```

Repeat for seed 1338. Verify the original shuffle and skip the first
5,720 unused training windows reserved by prior work. Keep the next
2,048 as the uniform control. Use the existing keyword rule to find
384 science and 384 procedure windows after that control. These labels
are rough proxies. They do not imply factual accuracy or text quality.

Replace 384 common positions selected with seed 738. Try science only,
procedure only and 192 of each in alternating order. A fifth run moves
exactly the mixed rows to the end. All arms have 524,288 training targets,
no duplicate row indices and the same first window. The last two runs
contain the same rows. Only their order differs.

Keep 128 unselected validation windows at offsets 2560 through 2687
of shuffle 671 and draw 64 windows for each topic from the remainder.
The random and topic groups do not overlap. Public questions play no
role in selection. Regard the mixed arm as primary. Report uniform
and original-pilot baselines as well as all other variants.

## Train and evaluate all five plans

```sh
python -m haru.domain_trial --data clean --plan plan-1337.json --base eleven-muon-1337/model.pt --output domain-1337 --device cuda
```

Repeat for 1338. Start every arm from its own seed's original pilot
weights. Use fresh AdamW with peak learning rate 0.00005, eight warmup
steps, 128 updates and batch size 16. Update the whole model, including
the shared embedding. Keep the same learning rate after warmup. Record
the original pilot without updating it. Compare per-window losses with
both the original pilot and the continued uniform control. Keep public
scores separate from training and row selection.

## Compare exported dense weights

Use the existing development samples. Encode them locally with the same
tokenizer. Transfer the question file only to the evaluation command.
It is independent of the row plans.

```sh
python -m haru.pilot_questions --tokenizer clean/tokenizer.json --exclude exclude --output questions.json
python -m haru.pilot_transfer --device cuda --questions questions.json --output scores domain-1337/*.pt domain-1338/*.pt
```

The first sample has 160 questions per task. The second has 128 different
questions per task. Score each option by summed log likelihood divided
by its character count. For the 80 pairs, normalize by answer token count
as in the original pilot and reject ties. Score in FP32. Each report
keeps predictions and the hashes of the questions and checkpoint.
These are development samples reused from earlier work.

Check the scorer on the original weights using the same question file.
Compare each count with the earlier CPU reports before interpreting
changes of only one or two items.

```sh
python -m haru.pilot_transfer --pilot-tokenizer clean/tokenizer.json --questions questions.json --output original eleven-muon-1337/model.pt eleven-muon-1338/model.pt
```

## Results

Both seeds used the same validation data. The two original CPU pilots
reproduced every earlier development task count. See the full measurements
for [1337](../results/domain/1337.json) and [1338](../results/domain/1338.json).
The table shows changes in mean NLL against uniform continuation. Lower
is better. The two numbers in each cell refer to seeds 1337 and 1338.

| Training plan | Random text | Science proxy | Procedure proxy |
| --- | ---: | ---: | ---: |
| Original pilot | +0.02555 / +0.02784 | +0.02660 / +0.02472 | +0.02609 / +0.02936 |
| Science | +0.00021 / +0.00077 | -0.00638 / -0.00620 | -0.00038 / +0.00049 |
| Procedure | +0.00004 / +0.00055 | -0.00030 / -0.00104 | -0.00186 / -0.00187 |
| Mixed | -0.00010 / +0.00074 | -0.00253 / -0.00403 | -0.00144 / -0.00001 |
| Mixed at the end | +0.00160 / +0.00130 | -0.00311 / -0.00395 | -0.00109 / +0.00033 |

Each topic improved most on its own proxy. Moving the mixed rows to the
end increased loss on random text on both seeds. Uniform continuation
accounted for most of the improvement from the original pilots.

| Training plan | First 640 | Second 512 | Both samples | Strict pairs out of 80 |
| --- | ---: | ---: | ---: | ---: |
| Original pilot | 221 / 229 | 167 / 167 | 388 / 396 | 1 / 1 |
| Uniform | 221 / 221 | 166 / 168 | 387 / 389 | 1 / 0 |
| Science | 220 / 222 | 167 / 166 | 387 / 388 | 1 / 0 |
| Procedure | 219 / 225 | 168 / 170 | 387 / 395 | 1 / 0 |
| Mixed | 222 / 224 | 168 / 168 | 390 / 392 | 1 / 1 |
| Mixed at the end | 221 / 227 | 167 / 164 | 388 / 391 | 1 / 0 |

The mixed model fixed five answers and lost two compared with uniform
on seed 1337. On 1338 it fixed four and lost one. Exact two-sided paired
binomial tests give p = 0.453 and 0.375. The three-answer gain on each
seed is too small to justify a change. Compared with the original pilots
the same models gained two and lost four. Keep uniform sampling as the
control and retain the topic probes for future corpus checks.
