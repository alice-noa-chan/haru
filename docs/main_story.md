# First full Haru v4 story run

## Completed runs

Both base models finished one shuffled pass of full batches on one
GeForce RTX 5090. The last checkpoint had the lowest selection loss in
each run. The [training report](../results/haru_v4_training.json)
records the selected checkpoints, evaluation and offline export checks.
Wall time includes the preflight and final checks in each training command.
The rate uses only the timed loop and counts non-padding prediction targets.

| Model | Parameters | Targets | Updates | Wall time | Targets/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Haru v4 | 19,358,528 | 217,614,029 | 30,985 | 15m 45s | 237,692 |
| Haru Large v4 | 98,752,000 | 202,230,304 | 30,984 | 38m 33s | 89,405 |

On 9,078 stories held out from checkpoint selection, Haru used 0.35322
bits per UTF-8 byte and Large used 0.33649. Large assigned higher probability
to the continuation in 7,883 stories. That gain came with 2.45 times the
training wall time. Both models struggled to follow a change to a story
fact. Haru kept its original answer in 47 of 48 pairs and Large did so in
46. CPU scoring reproduced the GPU counts.

See the [comparison with earlier models](haru_family.md) and
[local export instructions](haru_v4_export.md). Both exports passed
offline checks with Transformers 4.57.1 and 5.12.1. They are local files.

## Reproduce the schedule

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
