# Languages at 100M parameters

Haru uses Korean stories. Sora has a separate English corpus and vocabulary.
A shared decoder shape does not give the two models shared token IDs.
Never append Sora IDs to Haru rows. Encode original text with one frozen
vocabulary across all languages in a joint run.

Run `python -m checks.language_probe results/language_probe.json` for
eight original parallel sentences. Count exact round trips as well as
length. A short encoding can hide unknown tokens. This tiny test cannot
measure fluency or predict the corpus token budget.
