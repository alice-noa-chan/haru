# Can Sora tell an increase from a decrease?

Our earlier coin questions offered the right amount and the original
amount. A system can win by avoiding the original number. We added a
second foil that moves the count by the same amount in the wrong
direction. The two possible outcomes are identical within each pair
of prompts. Only the direction changes.

Build the data locally with the original pilot tokenizer.

```sh
python -m haru.count_data --tokenizer clean/tokenizer.json --output counts.json
```

There are 1,792 training prompts. Eight names, four nouns, two verb
pairs, two sentence forms, seven initial quantities and two directions
give every combination once. Evaluation uses new names and a new noun.
The first test keeps familiar verbs. The next changes the verbs.
Three more tests add a distractor, write quantities as digits or
change the amount by two. Each test has 56 pairs except the last,
which has 40. All nine possible answers must have a shared token
prefix and distinct last tokens. Check that no prefix repeats.

The primary measure is getting both directions right with unseen verbs
when choosing between the two possible outcomes. Also check selection
among all nine numbers, unrestricted top-1 prediction, ordinary text and
public tasks. This synthetic exercise does not measure ArithMark-4.

## Compare four objectives

```sh
python -m haru.count_trial --data clean --base eleven-muon-1337/model.pt --plan plan-1337.json --counts counts.json --output count-1337 --device cuda
```

Repeat for 1338. Use the uniform plan from the [topic study](domain.md).
Repeat its unchanged control and compare every checkpoint with the pilot.
All four additional runs keep that English stream. Add seven shuffled
pairs per update with weight 0.025. Only the loss sees the candidate IDs.

| Arm | Loss applied to a practice prompt |
| --- | --- |
| Old | Favor the answer over the original count |
| Opposite | Favor the answer over the count in the opposite direction |
| Absolute | Predict the answer over the full vocabulary |
| Middle | Average the opposite loss from block five and the final block |

The primary contrast is opposite versus old. Use a logistic loss on the
logit difference in the paired arms. All auxiliary training uses more
compute than uniform. No extra parameters remain at inference. Use the
same public scorer on all four models and compare with the repeated
control. Measure ordinary English loss before recommending any change.

## Separate wording from loss weight

The first run showed low unrestricted accuracy on new verbs. Repeat
the full-vocabulary objective in a two-by-two design. Make a new file
with `--expanded` in the data command, then pass that file to the trial
command with a fresh output folder. The original arm keeps weight 0.025.
Raise it to 0.1, diversify the sentences and verbs, or do both. Keep
the same people, starting quantities, answers, order and number of
practice examples. Sentence lengths can change. Continue to use words
for answers in training. Keep the digits test separate.

The new transfer set asks about marbles with two unseen actions. Use
the number of pairs with both unrestricted answers correct as its
primary result. Check the repeated absolute arm against its original
English loss and five evaluation groups before interpreting changes.

## Results with the original practice set

The two [1337](../results/counts/1337.json) and
[1338](../results/counts/1338.json) reports include the original pilot,
the repeated uniform control and all four objectives. The two uniform
runs reproduced every per-window validation loss from the topic study.
The synthetic training prompts added 28,112 prefix tokens per run.
The same 524,288 natural English targets were used in all arms.

Each entry below counts pairs where both directions were correct when
the options were the two possible outcomes. The first four tests have
56 pairs. The final test has 40. The two numbers use seeds 1337 and 1338.

| Objective | Familiar verbs | Unseen verbs | Distractor | Digits | Change by two |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uniform control | 0 / 0 | 1 / 1 | 2 / 0 | 0 / 0 | 3 / 0 |
| Old | 3 / 0 | 7 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Opposite | 10 / 14 | 4 / 11 | 5 / 2 | 0 / 1 | 1 / 5 |
| Absolute | 9 / 6 | 1 / 0 | 1 / 0 | 0 / 1 | 2 / 1 |
| Middle | 4 / 6 | 5 / 9 | 5 / 2 | 0 / 0 | 3 / 2 |

Training against the opposite change helped on familiar verbs. On unseen
verbs the direct contrast with the old-count objective went in opposite
directions across seeds. When the old count was the alternative at
evaluation, the old objective scored 24 and 13 on unseen verbs. With
two possible outcomes it scored 7 and 0. That gap is a reason to report
the harder test.

| Objective | Unseen verbs, nine numbers | Unseen verbs, full vocabulary | English NLL change | Public correct out of 1,152 |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 0 / 0 | 0 / 0 | 0 / 0 | 387 / 389 |
| Old | 0 / 0 | 0 / 0 | +0.000132 / +0.000202 | 386 / 391 |
| Opposite | 0 / 3 | 0 / 0 | +0.000030 / +0.000229 | 387 / 389 |
| Absolute | 1 / 0 | 1 / 0 | +0.001055 / +0.001292 | 385 / 390 |
| Middle | 1 / 1 | 0 / 0 | +0.000215 / +0.000392 | 387 / 390 |

Only full-vocabulary training produced any unrestricted pair success on
unseen verbs, and only on one seed. None of these changes establishes
general arithmetic reasoning or a public-task improvement.

## Wording and loss weight follow-up

We repeated the absolute arm and reproduced its English losses, all
five original count tests and every public prediction on both seeds.
The [1337](../results/counts/varied_1337.json) and
[1338](../results/counts/varied_1338.json) files include the new
marble questions. Each entry below gives both seeds in that order.
For each count test, the model had to predict both answers in the
pair over its full vocabulary. Each count test has 56 pairs per seed.

| Practice | Familiar verbs | Unseen verbs | Marbles | English NLL change vs uniform | Public correct out of 1,152 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original, 0.025 | 5 / 0 | 1 / 0 | 0 / 0 | +0.001055 / +0.001292 | 385 / 390 |
| Original, 0.1 | 37 / 33 | 4 / 4 | 0 / 0 | +0.004396 / +0.004444 | 390 / 392 |
| Varied, 0.025 | 1 / 0 | 0 / 1 | 2 / 0 | +0.001361 / +0.001294 | 387 / 388 |
| Varied, 0.1 | 18 / 12 | 0 / 6 | 0 / 0 | +0.004702 / +0.004681 | 391 / 386 |

Increasing the weight helped on familiar wording. That advantage
disappeared on the marble questions. No arm solved a single unrestricted
pair with digits or a change of two. All eight runs increased ordinary
English loss compared with the uniform control. Leave the extra count
loss off and keep the unseen actions as a check on future methods.
