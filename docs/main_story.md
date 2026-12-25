# First full Korean story run

Run `python -m checks.main_story` locally to verify the full pack,
target count and schedule. This default command never updates weights.
Prepare the questions with checks.gpu_questions first. Keep the exact
files and hashes together. The multilingual trial uses another vocabulary
and cannot be substituted here.

After approval for the full run and data transfer, use the same tested
PyTorch image and add `--execute` on a single BF16 GPU. It checks the
longest real batch before training. A batch has 64 rows and one
microbatch. Shuffle once with seed 1337. Drop the last incomplete batch
of 54 windows. Warm up for 620 updates then decay both learning rates
to 10 percent by update 30,984. These are initial schedule choices,
not tuned optima. The total training budget is about two targets per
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
