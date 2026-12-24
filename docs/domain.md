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
