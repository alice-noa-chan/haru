# Should Sora accept a specific edit?

Freeze the 100M-token dense model and the combined head from the
[candidate trial](candidate_review.md). The earlier guard predicted
a draft mistake. Here the target is the reduction in next-token loss
from applying a particular proposal. A harmful edit has negative value.

## Collect independent examples

```sh
python -m haru.value_data --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --source runs/candidate-lab/1337 --output runs/value-lab/1337
```

Repeat with seed 1338 in all three paths. Verify the original shuffle,
source row hashes, model, tokenizer and head files. Take the next 512
unused training rows after the candidate head's rows. Reserve two
separate validation slices at rows 6912 through 7039 and 7040 through
7167 in shuffle 671. Each row contributes 128 targets. Store the
features, labels and original losses locally. Check their hashes
before fitting or evaluating. Keep the second validation slice fixed
and use the same policies on both slices.

The primary test compares a learned accept decision with always
applying the identical one-pass edit. Require lower mean loss on both
slices for both seeds. Also check correct counts, first occurrences
and transfer to public questions before changing any defaults.

## Spend extra passes only on selected positions

The optional value decoder keeps the same 16 candidates and reuses
the combined head. One pass exactly reproduces the original edit.
Later passes update the rank, score, gap, entropy and relative
layer support using the last proposal. Each new score adjustment is
divided by the pass number. The dense layers run once. Only the
small scoring network repeats.

The four linear rules read twelve features including confidence,
the proposed probability shift toward repeated tokens and earlier
layer support. Each rule estimates the loss reduction for this
proposal and the next checkpoint. Keep the best positive estimate
seen so far, including the option of staying with dense at zero.
Continue only if the next estimate exceeds that value. Gather the
positions still active before calling the head again.

Use none for the untouched dense model. Low, medium, high and xhigh
allow up to one, two, four and eight head passes. These limits bound
computation. They do not imply better answers at higher effort.
