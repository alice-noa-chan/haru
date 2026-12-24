# One architecture and separate model families

The Haru decoder is shared by two independent projects in this repository.

| Profile | Model | Data | Planned release folder |
| --- | --- | --- | --- |
| haru | Haru-20M-v4 | Korean children's stories | Haru-20M-v4 |
| sora | Sora-20M-v1 | General English | Sora-20M-v1 |
| scale-100m | Unnamed size study | Undecided | None |

Both small models use the same dimensions in `configs/architecture/20m.toml`.
Keep separate tokenizer files, weights, data manifests, evaluation results
and model cards. The original Korean releases and the English pilot stay
under their historical names on disk. No weights are shared between languages.
Use separate model repositories when publishing. Nothing is published by these commands.

Run `python -m haru.profiles haru`, `python -m haru.profiles sora` or
`python -m haru.profiles scale-100m` to count parameters without allocating
weights. The 100M configuration is a size estimate. It does not approve a
training run or establish that the design scales. The historical experiments
still enforce their original limit of fewer than 20 million parameters.

## Prepare independent pilot samples

Run these commands from the repository root. Use fresh output folders.
The story command reads only story.train.jsonl and story.val.jsonl from
packed/haru-v3. It keeps validation examples out of tokenizer fitting and
removes exact matches after whitespace normalization. It leaves the test
split and the original 12K tokenizer untouched. Stories use 128 predictions
per row, keep a final EOS target and pad short rows on the right. Training
and validation ignore padding. Token counts include only real targets.
The original English comparison still uses complete 256-token windows.

```sh
python -m haru.prepare_stories --output runs/haru-v4-data
python -m haru.v4_pilot --profile haru --data runs/haru-v4-data --output runs/haru-story-pilot --muon-lr 0.01
python -m haru.v4_pilot --profile sora --data runs/haru4-data/clean --output runs/sora-pilot --muon-lr 0.01
```

For new English data use the [filtered sample instructions](../V4.md#filter-the-larger-research-sample).
Each named training run checks the data profile and all three file hashes.
Only the original filtered Sora pilot is recognized by hashes without a
profile label. New weights store the model identity in the checkpoint.
The commands above are short pilot examples. No full training run is scheduled.
