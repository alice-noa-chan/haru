# Korean story writing experiments

## Copy an opening word from a story

The earlier reader scored two answers supplied by the caller.
`StoryPointer` builds its own list from the Korean words in completed
sentences. It removes a small set of common particles when at least two
syllables remain. It keeps full strings so that two names can start
with the same syllables. The last fragment is the question. It can
guide attention but cannot supply a word to copy.

Each word has a recurrent state. At each sentence the state receives
the sentence characters, matches to the question and the grammatical
endings attached to this word. One shared network scores all words.
The output layer combines the next tokens of matching words with the
decoder's ordinary vocabulary probabilities. Shared prefixes add their
mass. A completed or unmatched word releases its share to the decoder.
The decoder can also start with a word outside the story.

This is an optional first-word mechanism. It does not track an arbitrary
number of later references. One-syllable words and ambiguous endings
need special attention when checking coverage.
