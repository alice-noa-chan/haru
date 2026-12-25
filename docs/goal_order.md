# Which intention still applies?

Two requests use the same words and tell the same story. Only the
assignment of actions to the old and current intentions changes.
For instance, one person used to want light and now wants to keep it
out. The other used to want darkness and now wants to let light in.

The current intention comes first in four of eight pairs per split.
The other four put it last. The three splits use familiar markers,
changed marker phrases, and unseen markers. Each split contains two
window topics and two display topics. The previous paired classifier
counts fragments over the whole request, so its match is identical
for both directions in all 24 pairs. The decoder still reads the
original token sequence. Check its generated answers separately.

The 48 new prompts are included in the document audit. They are
development examples written for this study.

## Learn to select one sentence

The optional sentence scorer fits a linear ranking model on current
and past sentence pairs. Its inputs are Korean words and short
fragments. Features present on both sides cancel before fitting.
Only the learned fragment scores are saved. With `--focus FILE`,
`haru.story_compose` uses the highest positive score to select a
sentence for the paired classifier. Equal top scores or no positive
score leave a multi-sentence request unanswered. Single sentences
pass through unchanged. The decoder always reads the complete prompt.

This model needs punctuation or line breaks between sentences.
It has no way to resolve two conflicting clauses in one sentence.
