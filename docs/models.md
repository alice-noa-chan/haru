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
