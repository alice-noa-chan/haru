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
