# Can earlier English contexts improve the next prediction?

Freeze the 11-block Sora pilot. Look for earlier contexts ending at
position j. At position t, only consider j smaller than t. The token
after that context is already visible. Compare the two contexts using
cosine similarity at blocks 5 and 11. Also check the last one to four
tokens for exact matches.

A small network scores each occurrence from its distance, draft
probability, draft confidence, match lengths and similarities. A
separate choice with score zero keeps the draft. Normalize all choices
together. Assign the draft its share of probability and add each
occurrence's share to its successor token. Repeated suggestions add up.
The first token has no earlier context, so the draft keeps all mass.

Compare five heads with identical initial weights and training examples.
Each has 289 parameters. All see distance and draft statistics. The
lexical head uses exact matches only. The middle and last heads add
one block each. The both head adds both blocks. The states head sees
both blocks without exact matches. The primary comparison is both
against dense. The other heads test which information matters.

Measure held-out English log loss, fixes and regressions. Separate
targets that can be suggested from those that cannot. The latter can
lose probability even if the top prediction is unchanged. Use the
existing public question samples for a separate transfer check.
No benchmark questions or answers enter training.

## Fit the heads

Use the first 1,024 unused training windows after replaying the pilot's
shuffle. Each update uses four rows of 128 predictions. Fit all five
heads once on the same 131,072 targets per seed. Keep every dense weight
fixed. Each checkpoint belongs to one exact base and tokenizer.

```sh
python -m haru.context_fit --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/context-lab/1337
```

Repeat with 1338 in both paths. Use new output folders. The stored
training losses describe individual batches and cannot compare runs.
