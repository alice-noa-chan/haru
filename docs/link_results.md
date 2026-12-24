# Does Sora use extra steps to follow facts?

The [experiment](links.md) used two frozen 100M-token Sora pilots.
Each reader trained for 256 CPU updates on 6,144 route prompts plus
2,048 ordinary prefixes. The first four readers per seed have 304,698
parameters each. Install one at a time for a total of 19,663,226.
The local and route readers saw the same inputs. The varied reader
changed wording while preserving nodes, edge order and labels. The
robust reader also saw 1,024 explicitly negative prompts and random
word substitutions. The last two changes were tested together.

## Following more links than the reader saw in training

The two columns in each cell use seeds 1337 and 1338. Each split has
192 pairs with 32 pairs per length. To count a pair, both highest-scoring
tokens must be correct over the entire vocabulary. The two questions
have identical token counts and different answers. Training contained
only one to four links. Results cover one, two, three, four, six and
eight links. See the full [1337](../results/links/chains-1337.json)
and [1338](../results/links/chains-1338.json) results.

| Effort | Maximum passes | Original route reader, new names | Varied reader, new action and question |
| --- | ---: | ---: | ---: |
| None | 0 | 0 / 0 | 0 / 0 |
| Low | 1 | 32 / 32 | 32 / 32 |
| Medium | 2 | 64 / 64 | 64 / 64 |
| High | 4 | 128 / 128 | 128 / 128 |
| Xhigh | 8 | 192 / 192 | 192 / 192 |

With familiar wording the local reader also reached 192 on both seeds.
Learning intermediate node labels was unnecessary for this result.
The shared operation follows one directed edge per pass by construction.
The learned part identifies those edges and finds the question's starting
point. No evidence here establishes general multi-step reasoning.

## Wording changes

| Split at xhigh | Local | Route | Varied | Robust |
| --- | ---: | ---: | ---: | ---: |
| New names | 192 / 192 | 192 / 192 | 192 / 191 | 192 / 191 |
| New action | 2 / 22 | 1 / 27 | 191 / 192 | 192 / 192 |
| New question | 89 / 6 | 114 / 17 | 192 / 192 | 192 / 192 |
| Both changes | 0 / 0 | 0 / 1 | 192 / 192 | 192 / 192 |
| Has a road to | 0 / 0 | 0 / 0 | 138 / 15 | 192 / 78 |
| Marks the way to | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

All four readers left the top prediction unchanged on 384 prompts
with a missing start node per seed. With explicitly denied links, the
varied reader incorrectly changed 2 and 39 answers. The robust reader
changed 0 and 4. Abstaining on these controls does not imply a correct
answer from the dense model.

## Locating the failure

The [offset diagnostic](../results/links/offsets.json) counts argmax
labels at the true node positions and at each question. On "marks the
way to", both robust readers missed all 3,072 true edges. They still
located 384 and 380 of 384 starting points. The action occupied five
tokens, requiring a source six positions back. The longest positive
relation in training occupied four tokens. This motivated a shared
source detector. The failed example is a development test from here on.
