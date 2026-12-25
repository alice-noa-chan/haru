# Korean story writing experiments

The [results and limits](#results-and-limits) explain which changes
helped. Use the dense training path for the base model. These optional
heads learn from separate demonstrations after a base checkpoint exists.
The experiments below used a Korean pilot with only 48 base updates.

## Check the pilot documents

```sh
python -m checks.story_overlap --profile haru-100m --data runs/haru-100m-sample --output runs/haru-100m-overlap.json
```

The scan validates the sample and reconstructs each document before
decoding. It removes the one shared token between consecutive windows
and never joins separate stories. It normalizes Unicode to NFC and
ignores whitespace when looking for complete prompts. It checks the
fixed, transfer and longer relation tests and the fabric prompts with
reference answers. A match saves a count and stops the command with
a nonzero status. Shorter fragments, paraphrases and other benchmarks
need separate checks. A clean sample says nothing about a future corpus.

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

## Test generation without choices

```sh
python -m checks.story_copy --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --output runs/story-copy
python -m haru.inference --profile haru --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --story-pointer runs/story-copy/pointer.pt --prompt "가희가 상자를 들고 있었어요. 가희는 준호에게 상자를 줬어요. 이제 상자를 가진 친구는" --max-new-tokens 8
```

Training uses the first word from each practice color and handoff
answer. Window questions teach the pointer to defer to the decoder.
Only the pointer changes. The saved weights require the matching base
checkpoint and tokenizer. The generation command accepts no answer list.
The check generates eight tokens and then compares the opening tokens
with the expected word. A pair passes only if both openings match.
This test does not measure sentence completion or door states.

Use separate output folders for two controls. `--varied` adds 120
practice prompts with different word orders, delays and verbs.
`--reduced` hides sentence letters except for two Korean negation
cues. Word identity, query matches and particle features remain
available. Both flags can be combined. The challenge split introduces
three people. Half the pairs ask about two different people in the
same story. The other half change a second handoff. These cases are
separate from the familiar templates and the original fixed questions.

Add `--handoffs` to practice two consecutive transfers. The second
sender depends on whether the first transfer happened. All four
combinations of giving and keeping appear in practice. The separate
`longer` test changes a third event after a distraction. It has eight
pairs with new names and a new object. The first two handoffs in this
test always succeed.

`--latest` replaces the GRU with a shared network over the last
mention of each word. It also sees whether the word occurred before.
A learned penalty lowers the score for each intervening sentence.
The number of model updates stays the same. This comparison tests
whether access to a recent role helps as the number of events grows.
The method can fail if a later mention is unrelated to ownership.

## Generate and compare alternative endings

`StoryWriter` uses the last decoder state, the previous token embedding,
two context vectors and a learned plan embedding. Two plan IDs let the
same prompt request different actions. A recurrent layer adds token
scores to the decoder after the opening word. The initial correction
is zero. The KV cache can return the same normalized hidden state used
by the dense output layer, without running the decoder a second time.

Only tokens observed in practice endings have learned corrections.
Every other token still competes with them. For training with a frozen
base, a single log-sum-exp stores the total weight of all unchanged
tokens. The loss and gradients match a full vocabulary softmax.

`EndingJudge` learns a separate score from the request, the proposed
text and the probability of the proposed actor. It cannot see the
plan ID or the position of an answer in the list.

Each practice example provides a goal, a story ending in a question
fragment, an actor, a plan ID, a continuation after the actor and
alternative endings. The goal and the final fragment each use the
mean of their frozen token embeddings. The writer learns the suffix
after the actor and the final EOS. The actor is supplied only during
training. The first suffix prediction uses the state at the last
actor token. Padding has no target loss. The judge compares the
demonstration with the alternatives under that same request.

The default keeps practice features in memory for small repeated
trials. Pass `--stream` to either training check to rebuild features
on demand. This bounds the number of examples per feature batch at
32 for the pointer and eight for the writer and judge. It costs extra
computation. The pointer and judge accumulate gradients before one
update, weighting the last group by its real size. The writer still
takes one step per batch. The raw demonstrations remain in memory.
Use the dense pilot's memory-mapped data path for pretraining text.

## Decode with both heads

`haru.story_compose` reads a goal and a story. The last fragment of
the story should mention the object to use. It generates the first
word from the pointer and decoder, then runs the two plans in parallel.
Both begin with the same generated actor. The KV cache includes the
prompt and each generated token exactly once. If the opening fails,
the result has no pick. The judge considers only nonempty endings that
reached EOS. A shared byte guard ensures that each ending stops between
complete UTF-8 characters. The output includes both attempts, their
scores and the zero-based index of the selected ending.

Because the plans share an actor, the judge cannot rescue a wrong
opening. Test owner selection separately. The saved heads require the
exact base, tokenizer and pointer used for training.

## Separate practice from new combinations

The controlled fabric task has four objects, four problems and two
demonstrated actions per problem. We reserve four of the sixteen
object and problem combinations. Both the correct and deliberately
wrong endings in practice exclude these combinations. A token-level
check compares complete prompts and suffixes without the actor name.

The familiar split changes the names. The combination split holds
back an object and problem pairing. The paraphrase split changes the
wording of the same four reserved problems. Each story comes with
two possible events, giving or keeping the object. The correct actor
must change. These tasks test recombination of demonstrated actions.
They cannot show that a model invented an action on its own.

## Run the bounded writing check

Use fresh output folders. The example uses the last-mention pointer.

```sh
python -m checks.story_copy --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --output runs/story-copy-latest --varied --reduced --handoffs --latest
python -m checks.story_writer --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --pointer runs/story-copy-latest/pointer.pt --output runs/story-writer-goal --copy-word --goal-only
python -m haru.story_compose --base runs/haru-dense-scale-check-48/model.pt --tokenizer runs/haru-v4-data/tokenizer.json --pointer runs/story-copy-latest/pointer.pt --heads runs/story-writer-goal/heads.pt --goal "햇빛이 너무 강해 눈을 뜨기 어려웠어요." --story "태호가 담요를 챙겼어요. 태호는 예나에게 담요를 건넸어요. 마침 담요를 들고 있던"
```

The writer takes 360 updates in batches of eight. The judge takes
100 updates on the same 48 demonstrations and their alternatives.
The decoder and pointer stay frozen. Evaluation reloads the saved
weights before generating any text. It never supplies an actor or
an ending to the generator. The exact check counts two different
complete references only once each. A pair passes if both actions
match after each version of the handoff. The separate judge control
counts how often the reference beats all three supplied alternatives.
An exact comparison can miss a good paraphrase. Inspect the samples.

The example enables `--copy-word`. When exactly one Korean word appears
both in the story and in its final fragment, the writer can choose to
repeat that word. The word includes its particle. No object name is
passed as a label during generation. If the match is ambiguous the
action is unavailable. The extra action ID is outside the vocabulary
and never enters the decoder. Each copied token advances the KV cache.
The writer takes just one step for that action. Its next training target
uses the hidden state after the whole span, as in cached generation.

Use `--copy-word --goal-only` to isolate the action from direct clues
about the actor and object. The writing layer sees the goal, the plan
and its previous tokens. A zero vector marks the start and the end of
a copy. The dense decoder still sees the complete sequence and adds
its usual vocabulary logits. The pointer and judge still see the story.
The judge uses the writer seed plus one, so changes in writer size do
not change its starting weights.

`--goal-memory` is a separate retrieval experiment. It stores only
the unique practice goal sentences. Two- and three-syllable fragments
vote for a matching goal. Fragments common to all goals get zero
weight. We strip common polite verb endings before matching because
shared sentence endings can outweigh a short topic word.
A tie or no overlap leaves the original representation in
place. The dense prompt always retains the original text. When enabled,
`matched_goal` shows what the writer and judge used. A shared noun
can be misleading, especially if the desired action changes or the
request includes a negation. Report this condition separately from
unassisted paraphrases.

## Try new materials and unrelated goals

Run `python -m checks.writing_transfer` with the same `--base`,
`--tokenizer`, `--pointer` and `--heads` as the compose command and
a fresh `--output` JSON path. No weights change. Four materials are
absent from practice. One control mentions the other child after the
handoff without moving the object. Another rephrases the goal.
The final five prompts ask for a genuinely different use. Four share
a topic word with a practice goal. Read the proposed endings directly.
The old references cannot grade a new purpose.

## Check a larger profile without training

```sh
python -m checks.story_preflight --profile haru-100m --data runs/haru-100m-sample --output runs/story-preflight-100m.json
```

This checks the sample and tokenizer hashes, builds random weights
and computes gradients on two practice examples. It checks the longest
and shortest shared word lengths in tokens for this tokenizer.
It uses a nonzero writer projection so that the first backward pass exercises the
recurrent layer. It compares full and cached hidden states as well
as writing actions after a copied word. The base is frozen, no
optimizer is created and the command saves only measurements.
Use the separate dense batch check to exercise the base gradients.

## Results and limits

The [saved measurements](../results/story_writer.json) include the
checkpoint and sample hashes, settings, selected outputs and the
failed requests with changed goals. Runs used FP32 on CPU with two
threads. These are small development checks. The wording and some
failure cases were visible during development.

### Opening word without choices

The frozen decoder alone passed no pairs. Each entry counts pairs
where both generated answers began with the right tokens. A dash
means that a test was added after that run. All pointers used seed
41 and 120 updates. Each row adds the change shown to the previous row.

| Pointer | New names | Fixed wording tests | Three people | Third handoff |
| --- | ---: | ---: | ---: | ---: |
| GRU on initial examples | 23/24 | 2/32 | — | — |
| Add varied wording | 24/24 | 9/32 | 1/24 | — |
| Limit letters to negation cues | 24/24 | 24/32 | 12/24 | — |
| Add paired transfers | 24/24 | 24/32 | 24/24 | 0/8 |
| Replace GRU with last mention | 24/24 | 24/32 | 24/24 | 8/8 |

The last reader has 386 trainable parameters. It passed all 16
fixed color pairs and eight of 16 holder pairs. The 16 door pairs
from the earlier two-choice evaluation are outside this test. A
correct opening did not guarantee a grammatical continuation.

### Two complete endings

The next table counts requests where both distinct actions matched
the references exactly, including the correct actor and object.
All rows use the same last-mention pointer. The seeds here vary the
writer and judge. They do not vary the frozen base or the pointer.

| Writer condition | Seed | Familiar tasks | New combinations | Reworded goals |
| --- | ---: | ---: | ---: | ---: |
| Full context | 41 | 16/24 | 0/8 | 0/8 |
| Add the copy action | 41 | 13/24 | 4/8 | 0/8 |
| Copy and isolate the plan | 41 | 24/24 | 8/8 | 2/8 |
| Copy and isolate the plan | 42 | 22/24 | 8/8 | 0/8 |
| Copy and isolate the plan | 43 | 22/24 | 8/8 | 2/8 |
| Also retrieve a practice goal | 41 | 24/24 | 8/8 | 8/8 |

For seed 41, the isolated writer has 140,768 parameters and the
judge has 36,865. In the separate supplied-answer control, the judge
ranked the correct ending above all three alternatives in 12 of 16
new combinations. It lost four comparisons to a different goal.
Both generated candidates often pass, so successful generation alone
does not establish that the judge can reject poor solutions.

With retrieval, rebuilding features with `--stream` produced the same
80 texts and 40 picks as keeping the features in memory. The ranking
losses differed slightly because of floating-point accumulation.

### What happens when the purpose changes?

On four new materials with two possible owners each, the isolated
writer at seed 41 generated both reference actions on eight of eight
requests. Mentioning the other person after the handoff left the count
at eight. Rewording the goals reduced it to two. Retrieving practice
goals raised the reworded count to eight. These requests share words
with the four stored goals. The retrieval rule was adjusted after
polite endings interfered with a match.

On five new purposes, inspection found no convincing solution among
the ten endings in either condition. For example, when asked to let
sunlight brighten a room, the model suggested blocking it. Retrieval
also mapped an unrelated request about hiding a gift to a cold kitten.
The judge always chooses among completed attempts, even when both
are poor. Keep retrieval experimental. Neither a new combination
nor a different wording establishes original problem solving.

The [paired purpose trial](story_purpose.md) tests both directions
for each topic with separate practice heads. It also checks which
requests receive no answer and which produce the opposite action.

### Scale and data checks

Neither sample contained any of the original 272 normalized evaluation prompts
among its 8,000 training and 1,000 validation documents. These samples
use different tokenizers on the same source material.

The random 98,752,000-parameter Korean decoder passed the separate
dense gradient check on 198 targets. The pointer, writer and judge
also received finite gradients in the two-example check. The largest
absolute difference between cached and full hidden states was
0.00000713 across 12 writing actions, including a two-token copy.
These gradient checks made zero optimizer updates. A later
[two-update recovery test](dense_checks.md#does-a-100m-checkpoint-restore-both-optimizers)
also passed on CPU. This leaves
GPU memory, mixed precision, recovery on the intended hardware and
the full corpus audit unverified. See the [remaining checks](dense_checks.md#before-committing-a-large-compute-budget).
