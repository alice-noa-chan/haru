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

## What changed

The [parallel probe](../results/language_probe.json) required 61 Korean,
342 English and 463 Japanese tokens with the Korean vocabulary. The
[joint vocabulary](../results/joint_vocabulary.json) used 71, 98 and
105 respectively. All 24 sentences decoded exactly. On the larger
held-out slices, Korean increased from 52,087 to 55,424 tokens, English
fell from 182,117 to 51,021 and Japanese from 597,758 to 93,982.
These are token costs for fixed texts. English had only 18 held-out
documents, with a very different style from the stories.

The [two-seed CPU trial](../results/joint_trial.json) gave these mean
final validation losses in nats per target. Compare rows within each
column. All rows use the same joint vocabulary.

| Korean / English / Japanese target shares | Korean | English | Japanese |
| --- | ---: | ---: | ---: |
| 100 / 0 / 0 | 7.529 | 11.022 | 11.481 |
| 75 / 25 / 0 | 7.841 | 8.313 | 11.103 |
| 75 / 12.5 / 12.5 | 7.794 | 9.105 | 8.115 |

The original Japanese training file had 1,926 nonempty lines, with
1,257 distinct stripped strings. After reserving validation and applying
the filters, 775 training stories remained. They contain 146,798
targets. A 12.5 percent share of a 202M run would need roughly 25M
Japanese targets, or over 170 passes over this sample. Repetition at
that level is a poor test of generalization. Keep the first full run
Korean. A separate multilingual run needs more reviewed English and
Japanese text and a new joint vocabulary fitted on that distribution.
These short trials provide no evidence of conversational fluency.
