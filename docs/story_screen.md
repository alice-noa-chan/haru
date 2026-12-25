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
