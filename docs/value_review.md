# Should Sora accept a specific edit?

See the [two-seed results](value_results.md) for the decision,
the equal-pass comparison and the public question scores.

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

## Fit and score the decisions

```sh
python -m haru.value_trial --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --source runs/candidate-lab/1337 --output runs/value-lab/1337
```

Use only the 65,536 fit targets to learn the four rules. At each
checkpoint, the training labels are the change in the true token's
log probability from dense at this depth and the next depth. Use
zero when it falls outside the shortlist. At eight passes there is
no next depth. The final rule uses only its current estimate.

Compare low effort with always applying the proposal. Include the
original error guard, fixed depths and adaptive limits. A separate
control fits one positive score multiplier within the original top
16. It can improve probability estimates without changing their
ordering. All policies leave the total shortlist probability intact.
Count actual passes per position and report paired standard errors
over 128 windows in each validation slice.

## Check transfer to public questions

```sh
python -m haru.value_public --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --source runs/candidate-lab/1337 --output runs/value-lab/1337 --exclude runs/haru4-data/exclude
```

Run again with `--replicate` for the other 640 questions. Keep all
rules fixed. The first 512 questions and the other 640 come from
the earlier candidate evaluation. They have no rows in common.
Score the options using summed log probability per character.
Compare all four efforts with dense and with the unguarded one-pass
edit. In particular, check whether allowing a second pass at medium
effort helps on both seeds and both question samples. The accepted
count measures positions where the policy applied a nonzero edit.

## Compare the same number of randomly placed passes

```sh
python -m haru.value_routing --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --source runs/candidate-lab/1337 --output runs/value-lab/1337
```

Hold earlier decisions fixed. For each window count how many eligible
positions the rule chose for the next stage. Compare that choice with
a uniform draw of the same size from those positions. Both policies
can keep a better earlier edit. Compute the exact expected change in
loss by multiplying the sum of all eligible changes by the fraction
chosen. Divide by all targets in the window, including positions that
stopped. The paired standard error uses differences across windows.

This offline diagnostic evaluates even the skipped edits. It measures
the value of choosing where to spend the same number of passes. It
cannot measure wall time or GPU speed.

## Generate with a fitted rule

```sh
python -m haru.value_generate --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --source runs/candidate-lab/1337 --output runs/value-lab/1337 --prompt "The sky is" --effort medium --max-new-tokens 16
```

Replace the prompt and generation options with `--compare` to run
all five efforts on the same 16 prefixes as the candidate study.
Count duplicate four-token spans in the next 16 tokens, excluding
the prompt and anything after the end marker. These short greedy
samples can flag repetition. They do not measure answer quality.
