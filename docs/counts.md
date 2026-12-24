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
