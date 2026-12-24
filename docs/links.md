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

Keep the original logits unless the most likely completed answer has
more than half the mass and exceeds the draft's top probability. Otherwise
mix the completed answers with the draft, assigning all remaining mass
to the draft. The threshold is fixed. Learning controls the source,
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
