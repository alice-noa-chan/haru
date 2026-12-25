# Korean story screen

Run `python -m checks.screen_stories runs/scale/screen.json` after
the source audit. This checks the raw bytes and document counts
against the packed source manifest. Save the excluded row indices
under runs only. The counts can overlap. The contact pattern catches
some ordinary numbers as well as contact details. A term match can
also occur in a story about prevention. The language heuristic flags
missing Korean syllables or a majority of Latin letters. Four new
writing prompts are checked as exact substrings.

This is a conservative first pass. It cannot establish suitability
for children, rule out personal information or decide licensing.
Keep the original data and the held-out test files unchanged.

Use `python -m checks.screened_pack --output runs/haru-v4-screened`
for a separate full pack. Add `--pilot` and choose another path for
8,192 training documents and 512 validation documents. The copier
checks source hashes and follows EOS boundaries across windows.
The original pack must have zero removed duplicates so the raw
document indices match the packed order. The filtered files retain
the original vocabulary and should still be treated as private.
The default source is the 8,192-entry Haru pack in runs/haru-v4-stories.
For haru_large use `--root runs/haru-100m-stories` and a separate
output. Both models use the same document exclusions.
