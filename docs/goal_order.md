# Which intention still applies?

Two requests use the same words and tell the same story. Only the
assignment of actions to the old and current intentions changes.
For instance, one person used to want light and now wants to keep it
out. The other used to want darkness and now wants to let light in.

The current intention comes first in four of eight pairs per split.
The other four put it last. The three splits use familiar markers,
changed marker phrases, and unseen markers. Each split contains two
window topics and two display topics. The previous paired classifier
counts fragments over the whole request, so its match is identical
for both directions in all 24 pairs. The decoder still reads the
original token sequence. Check its generated answers separately.

The 48 new prompts are included in the document audit. They are
development examples written for this study.

## Learn to select one sentence

The optional sentence scorer fits a linear ranking model on current
and past sentence pairs. Its inputs are Korean words and short
fragments. Features present on both sides cancel before fitting.
Only the learned fragment scores are saved. With `--focus FILE`,
`haru.story_compose` uses the highest positive score to select a
sentence for the paired classifier. Equal top scores or no positive
score leave a multi-sentence request unanswered. Single sentences
pass through unchanged. The decoder always reads the complete prompt.

This model needs punctuation or line breaks between sentences.
It has no way to resolve two conflicting clauses in one sentence.

## Repeat the comparison

Use a saved adaptive writer from the [paired trial](story_purpose.md).
Choose a new output folder for each writer.

```sh
python -m checks.focus_trial --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --pointer runs/story-copy-latest/pointer.pt --heads runs/purpose-adaptive-41/heads.pt --output runs/focus-41
```

Nine pairs share the same activity on both sides. They cover reading,
running and visiting a mountain. Only the time markers differ. The
scorer uses 100 full-batch updates from zero weights. This experiment
keeps the decoder, actor pointer, writer and judge frozen. It compares
the whole request, its last sentence and a learned choice. Every method
uses the same task prefixes. A declined request fails the strict pair.

To generate with the saved scores, add `--task-prefixes --focus
runs/focus-41/focus.json` to the corresponding `haru.story_compose`
command. The comparison also checks that the scorer leaves the earlier
32 paired requests and five open requests unchanged.

## Results and limitations

The [saved comparison](../results/goal_order.json) contains all counts,
checkpoint hashes and examples. All three adaptive writers gave the
same strict pair counts. The sentence model was deterministic and had
the same 23 learned scores in all runs. Each cell below counts pairs
with four exact, complete endings out of eight.

| Goal input | Familiar | Changed phrase | Unseen markers |
| --- | ---: | ---: | ---: |
| Whole request | 0 | 0 | 0 |
| Last sentence | 4 | 4 | 4 |
| Learned sentence choice | 8 | 8 | 0 |

The whole-request model found the correct owner on all 48 requests
but generated 48 opposite actions among its 96 endings. Choosing the
last sentence helped only when that position carried the current goal.
The learned scorer generated no opposite actions. It declined all 16
requests with unseen markers. In that split it answered fewer requests
correctly than the last-sentence control.

The changed phrases retain fragments from the practice markers.
Selecting a sentence by those fragments cannot establish general
understanding of time, changes of mind or original problem solving.
The dense decoder and its default generation behavior are unchanged.
