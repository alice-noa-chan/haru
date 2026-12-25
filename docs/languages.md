# Languages at 100M parameters

Haru uses Korean stories. Sora has a separate English corpus and vocabulary.
A shared decoder shape does not give the two models shared token IDs.
Never append Sora IDs to Haru rows. Encode original text with one frozen
vocabulary across all languages in a joint run.

Run `python -m checks.language_probe results/language_probe.json` for
eight original parallel sentences. Count exact round trips as well as
length. A short encoding can hide unknown tokens. This tiny test cannot
measure fluency or predict the corpus token budget.

The local joint trial uses the screened Korean pilot, the filtered
English pilot and the train and validation files of
[TinyStories-Japanese](https://huggingface.co/datasets/kai271/TinyStories-Japanese/tree/1fc61332afc4cc9fa77160b10e1a9b23cac467e3).
The card lists MIT and synthetic stories. Keep the source files as
`runs/scale/ja/train.txt` and `val.txt`. The combined file would mix
splits. Run `python -m checks.joint_vocabulary runs/scale/joint`.
Reconstruct text before re-encoding. Remove one overlapping token at
each window boundary and reject broken documents. Validation documents
take priority over training duplicates. Fit BPE on training text only.
This creates separate local research packs. They are not compatible
with existing model weights or the screened Korean training pack.

Run `python -m checks.joint_trial runs/scale/joint runs/scale/languages`.
All six CPU runs use the same shared vocabulary, 20M shape, 32 AdamW
updates and 16,384 targets. Compare eight Korean windows with six
Korean plus two English windows, then replace the last English window
with Japanese. The fixed validation sample has 24 windows per language.
This isolates early learning on the chosen slices. The experimental
ratios are not a recommendation for the full corpus.
