# Follow a chain of facts with one shared reader

A dense model produces a draft. A separate causal reader predicts two
offsets at each token. One points from a destination back to its source.
The other points from a question to the starting token. Offset zero
means no source or no question. The reader can look back 12 tokens at
each position. It does not see the dense prediction or the answer key.

A shared operation follows one link per pass. The state is a distribution
over token IDs. Each pass sends mass from a source to its destinations.
When several links share one source, divide the available mass between
them. Collect the mass that reaches a token with no further link. Only
links visible at the prediction position can participate.

| Effort | Pass limit |
| --- | ---: |
| none | 0 |
| low | 1 |
| medium | 2 |
| high | 4 |
| xhigh | 8 |

Mix the completed answers with the draft only if the most likely
completed answer has more than half the mass and exceeds the draft's
top probability. Assign all remaining mass to the draft. If either
check fails, keep the original logits. Learning controls the source,
the question and the probability of another step. The reader can skip
requests that cannot reach the threshold. It never changes dense weights.

A node here is one vocabulary token. The reader cannot distinguish
different entities with the same token ID. A local edge longer than the
offset window is out of scope. These are important limits when interpreting
the test as evidence about reasoning.

## Controlled English examples

Each prompt contains two disjoint routes of equal length. Shuffle all
facts before asking about the first route. Swap the two destinations
in the paired prompt. The answer changes while the question and token
counts stay the same. A strict success requires both complete vocabulary
predictions to be correct. A reader that always picks the first or
last mentioned node should fail many pairs.

Use 1 to 4 links in training. Test new node names at 1, 2, 3, 4, 6
and 8 links. Hold out an action phrase, a question template and both
together. Also ask about nodes with no outgoing fact. Report whether
the reviewer overrides the draft on these unsupported requests.
The model receives only token IDs. Training labels for local links
and the route are separate from inference inputs.

## Train two versions

Each update contains 12 route pairs and eight ordinary English prefixes
from training rows unused by the dense pilot. Every position in the
English prefixes is a negative example. The local version learns just
the offsets. The route version also learns which node to reach at each
step and where to stop. It adds 0.2 times the mean negative log
probability of those supervised nodes. Both versions keep all 11 dense
blocks and the original embedding frozen.

```sh
python -m haru.link_train --base eleven-muon-1337/model.pt --data clean --output local-1337 --seed 910
python -m haru.link_train --base eleven-muon-1337/model.pt --data clean --output route-1337 --seed 910 --route
```

Use seed 911 for both versions on base 1338. Compare the local and
route objectives within each seed. Training uses synthetic facts and
intermediate labels. This measures supervised transfer to longer paths.
It does not establish that the original dense model learned to reason.

## Compare both readers without retraining

```sh
python -m haru.link_eval --base eleven-muon-1337/model.pt --tokenizer clean/tokenizer.json --local local-1337/reader.pt --route route-1337/reader.pt --output chains-1337.json
```

Score 32 pairs at each length and wording. Count complete pairs and
individual correct answers. A fix turns a wrong top prediction into
the right one. A loss does the reverse. For missing sources count any
change to the dense top prediction as an override. Each reader scores
all efforts using the same frozen weights and intermediate states.
The main transfer test uses six and eight links with new names, then
checks whether the result survives the wording changes.

## Wording follow-up

The first route model followed long paths with familiar wording but
rarely recognized "takes you to". Repeat the route objective using
`--route --varied` in a new folder. A separate random stream changes
only phrasing. The node IDs, edge order, endpoints and English negative
examples stay fixed. Pass this third reader to the evaluation command
with `--varied varied-1337/reader.pt`.

The fresh split uses a new graph seed, the relation "has a road to"
and a question beginning with "Our route starts at". No version trains
on either exact phrase. Check the six- and eight-link results separately.
The earlier wording tests are now development checks.

## Check explicit negatives and new phrasing

Use `--route --varied --robust` to replace some internal words in long
relations and question endings while preserving the endpoints. Add
four prompts with explicitly absent or irrelevant links per update.
These are extra examples. This combined test cannot isolate the effect
of the substitutions. Use `--robust robust-1337/reader.pt` at evaluation.

Use new graph seeds for "marks the way to" and "does not lead to".
For the first, ask a new question form beginning with "We leave from".
For the second, count any top prediction override as a false intervention.
Check the earlier route tests for regressions.

## Generate one answer

Use a link reader only with the Sora checkpoint and tokenizer it was
trained with. Ask for one new token. Use `--effort none` to see the
dense prediction on the same prompt.

```sh
python -m haru.inference --profile sora --base eleven-muon-1337/model.pt --tokenizer clean/tokenizer.json --links route-1337/reader.pt --effort medium --max-new-tokens 1 --prompt "Routes: red leads to blue. blue leads to gold. Start at red. The last stop is"
```

The link reader is independent of the earlier `--review` weights and
does not use the loop, hybrid or adaptive settings. It operates only
on the visible prefix at generation time.

## Check where a reader could change a public answer

Use the [cached evaluation inputs](long_rate.md) from the four full
public tasks. The audit checks the same tokenizer, ordered requests and
base checkpoint. It examines only positions that predict answer tokens.

```sh
python -m haru.link_audit --requests requests.json.gz --reference results/long_rate/old-1337.json --output audit-1337.json route-1337/reader.pt varied-1337/reader.pt
```

A possible intervention requires more than half the total mass on one
completed token. The maximum budget bounds every shorter budget because
finished mass never decreases. If the count is zero, the reviewer must
keep all draft logits. A nonzero count is an upper bound. It requires
full scoring to establish any change in accuracy.

## Shared source detection

In the previous tests "marks the way to" occupied five tokens, one more
than the longest training phrase. The offset classifier never saw a
positive edge at the required distance of six. The new `--kind span`
reader learns a source score from the token before a possible node and
a separate end score from seven local tokens. It applies the same source
detector at all 12 distances. Subtract 1.5 per token of distance before
normalizing source scores to favor nearby markers.

Repeat the robust run with `--kind span` and identical training data.
The phrase that identified the issue now serves as a development check.
Reserve a longer unseen relation for a separate comparison. Use the same
inference command for both types. Checkpoints without a type field keep
the original offset classifier.

Pass the new reader with `--span span-1337/reader.pt` to the evaluation
command. Add two more splits with the same new graphs and questions.
Both relations use six tokens. "Has a direct road leading to" states
a fact. "Does not have a road to" denies it. Check both correct pairs
on the first split and false overrides on the second.

## Match the length of positive and negative examples

The first span reader sometimes treated a long denial as a positive
link. Train one more span reader with `--route --varied --robust --kind span
--longer`. This expands the training pool with six affirmative and six
negative relation phrases. The number of training examples stays fixed.
Keep the previous tests as development checks.

Pass `--longer longer-1337/reader.pt` in addition to `--span` to test new
graphs with "has a long bridge to" and "has no long bridge to". The only
change between the two versions of each fact is "a" versus "no".
Count correct pairs on the affirmative set and false interventions
on the negative set before choosing a reader.

The extra `choice` split puts both kinds of fact in the same prompt.
Each source has one real bridge and one denied bridge. Shuffle all facts.
In the second prompt swap "a" and "no" at the final fork. Every name
stays in place. A pair counts only if the prediction follows the stated
bridge on both prompts. The reader sees no labels at inference.

Run these commands from the repository root to train the last variant
in a new directory and try a two-link question. For a saved run,
skip training and point `--links` at its `reader.pt` file.

```sh
python -m haru.link_train --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --data runs/haru4-data/clean --output runs/links-lab/longer-1337 --seed 910 --route --varied --robust --kind span --longer
python -m haru.inference --profile sora --base runs/haru4-data/checkpoints/eleven-muon-1337/model.pt --tokenizer runs/haru4-data/clean/tokenizer.json --links runs/links-lab/longer-1337/reader.pt --effort medium --max-new-tokens 1 --prompt "Routes: red leads to blue. blue leads to gold. Start at red. The last stop is"
```

## Replay affected public answers

To check the effect on task accuracy, recompute every candidate answer
with and without review in FP32 on CPU. Check the unedited score against
the saved reference within 0.001 nats. Keep the exact reference scores
elsewhere. Replay the resulting file with the local harness. The file
records the reader hash and how many answers used the CPU check.

```sh
python -m haru.link_rescore --requests requests.json.gz --scores dense.json --base eleven-muon-1337/model.pt --tokenizer clean/tokenizer.json --reader varied-1337/reader.pt --output checked.json
python -m haru.cached_eval --model eleven-muon-1337/model.pt --tokenizer clean/tokenizer.json --scores checked.json --output metrics.json
```
