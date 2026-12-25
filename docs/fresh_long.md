# Check whether the half mix keeps helping after 48 updates

The [short comparisons](fresh_results.md) found small gains on two
training draws. Run a new 192-update comparison from each original
100M-token Sora checkpoint. Keep the optimizer state live throughout.
Save weights after updates 48, 96 and 192. Compare the last step
even if an earlier snapshot looks better.

Use the original unused pilot shuffle after the two shorter draws.
Take 384 distinct windows for dense. The half run retains the first
window of each pair and replaces the second. Each 48-step group
contains 48 pilot, 43 education and five June windows. Exclude the
extra windows sampled in both earlier draws. Each arm uses 98,304
targets. Keep AdamW at 0.00005 after eight warmup steps with weight
decay 0.01, no dropout and a gradient norm limit of one.

Set both `OMP_NUM_THREADS` and `MKL_NUM_THREADS` to four. Repeat the
command with 1338 in all paths. The control directory verifies the
starting checkpoint and original data order. Both arms train anew.

```sh
python -m haru.fresh_long --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --control runs/joint-continue-1337 --data runs/haru4-data/clean --education runs/education-extra --recent runs/recent-2026-25 --output runs/long-mix-1337
```

## Decision before scoring

Use separate pilot, education and June validation panels. Exclude
the earlier mix panels and any shared 13-token span with the training
files. Weight the three sources equally. Keep the previous screen.
At update 192 require a mean loss reduction of at least 0.001 per
seed against dense, with no source regression larger than 0.002.
Report each model's change from the starting checkpoint separately.
A relative win can still hide a loss on one source. Any additional
web sample serves as an independent diagnostic and cannot change
the rule. No public questions enter model selection.

## Freeze the validation panels

```sh
python -m haru.long_panels --data runs/haru4-data/clean --education runs/education-extra --recent runs/recent-2026-25 --output runs/long-panels.json
```

Skip the original 1,024 monitoring rows, the first 8,000 rows of
the development shuffle, and samples from the checkpoint, light
auxiliary and short mix studies. Take up to 64 candidates per source
in a fixed random order. Each extra source uses the first window
of each eligible validation host. Remove windows sharing any exact
13-token span with any of the three full training files. Keep the
same number per source, up to 32. Store the selected row numbers
and their checksums before scoring any weights.

## Protect evaluation documents

The English pilot reader in `haru.v4_data.documents` skips any
JSONL or Parquet record marked `split="eval_only"`. This also keeps
these records out of pilot tokenizer fitting. Keep evaluation files
in their own directory. Other tools may ignore this marker.

## Compare checkpoints

Use the training command with `haru.long_eval` as the module.
The [fixed panels](../results/long-mix/panels.json) contain 32 windows
per source. We removed eight of 64 pilot candidates, 13 of 64
education candidates and four of 44 June candidates before taking
the first 32 survivors per group.

Score the starting pilot, the original-source model and the half
mix on the same targets. Record loss changes per window so that
uncertainty calculations can preserve the pairings across seeds.
Also score the same shared training row from the first 24 and
last 24 updates. The last group is unseen until update 169.
A recent training example can improve much more than a held-out
one. Neither training group contributes to selection.

## Independent May web check

Keep the [May English HQ shard](https://huggingface.co/datasets/openbmb/Ultra-FineWeb/tree/b25e6334cba2092ddabd9e0ca108810dbe5a0b9f/data/ultrafineweb_l1_en_hq/CC-MAIN-2026-21)
sample for evaluation only. Its 1,024 documents came from different
hosts between May 8 and 21, 2026. These are collection dates.
Quality estimates do not verify facts. Preserve the source attribution,
[Common Crawl terms](https://commoncrawl.org/terms-of-use) and original page rights.

```sh
python -m haru.may_panel --data runs/haru4-data/clean --education runs/education-extra --recent runs/recent-2026-25 --output runs/may-panel.json --may D:/datasets/sora-pilot-public/ultra-fineweb-2026-21-hq-p0001-eval-only/english-eval-only.jsonl --june-docs D:/datasets/sora-pilot-public/ultra-fineweb-2026-25-hq-p0001/english.jsonl
```

Verify that no May hostname occurred in the June sample. Take the
first 192 complete windows from different documents in the pinned
file's UID hash order. After the same 13-token exclusion, reserve
the first 128 survivors. Evaluate only the starting weights and
the two final checkpoints per seed on these 32,768 targets.
This source does not enter the three-way average.

Use the training command with `haru.may_eval` as the module and add
the following arguments. Change the peer directory to 1338 for
the other seed.

```sh
--may D:/datasets/sora-pilot-public/ultra-fineweb-2026-21-hq-p0001-eval-only/english-eval-only.jsonl --peer runs/peer-lab/1337
```

The [May panel](../results/long-mix/may-panel.json) excludes 28 of
192 candidates for shared phrases. We also test the original
[peer](peer.md) at all five effort settings on this panel.
Verify the original weights and gate hashes against the earlier
peer report. The reviewer stays attached to its own frozen pilot.
The two final continuations use plain dense inference.

## Uncertainty on the fixed validation sources

```sh
python -m haru.long_summary runs/long-mix-1337/evaluation.json runs/long-mix-1338/evaluation.json
```

Average the two loss changes for each window first. Draw windows
with replacement within each source, giving each source equal
weight. The interval uses the 2.5th and 97.5th percentiles of
10,000 resamples. This measures sensitivity to the sampled windows
conditional on two specific training seeds. It cannot quantify
uncertainty over other training seeds, domains or training budgets.

See the [longer comparison](long_mix_results.md) for the full results.
