# First full Haru v4 story run

The default is Haru with 19,358,528 parameters and 8,192 vocabulary
entries. The separate 98,752,000-parameter model requires an explicit
`--profile haru_large`. Its older pack is in runs/haru-screened.
Its timing and quality measurements do not predict exact Haru results.
The [verified Haru schedule](../results/haru_v4_main_plan.json) covers
217,614,029 real targets. The CPU check used the 64 longest rows,
computed gradients and made zero optimizer updates.

Rebuild the local Haru inputs from the audited Korean source files.

```sh
python -m haru.pack_stories --profile haru --pilot runs/haru-v4-balanced --audit results/story_source.json --length 256 --output runs/haru-v4-stories
python -m checks.screened_pack --output runs/haru-v4-screened
python -m checks.gpu_questions prepare runs/scale/haru-questions.json
```

Run `python -m checks.main_story` locally to verify the full pack,
target count and schedule. This default command never updates weights.
Prepare the questions with checks.gpu_questions first. Keep the exact
files and hashes together. The multilingual trial uses another vocabulary
and cannot be substituted here.

After approval for the full run and data transfer, use the same tested
PyTorch image and add `--execute` on a single BF16 GPU. It checks the
longest real batch before training. A batch has 64 rows and one
microbatch. Shuffle once with seed 1337. Drop one leftover window.
Warm up for 620 updates then decay both learning rates to 10 percent
by update 30,985. These are initial schedule choices,
not tuned optima. The total training budget is about 11 targets per
parameter. Treat this as a first study of Korean story generation.

Check validation on 1,024 fixed windows and compare 256 seen rows every
1,000 updates. Keep best validation weights independently of the latest
recovery state. Each save triggers a separate question report for
the 48 paired questions and four writing prompts. Decode those files
with checks.gpu_questions. Report strict pairs and inspect the actual
text. No public benchmark submission is part of this command.

Copy recovery files off the rental before destroying it. On a replacement
machine restore the same pack, code, PyTorch build and output directory.
Use `--execute --resume`. Recovery starts at the last complete saved
update. A finished report prevents accidental retraining.
