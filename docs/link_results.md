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

## Sharing a source detector across distances

With the span reader the whole model uses 19,644,148 parameters. The
new source detector and the original fixed-offset reader used the same
robust training batches. See [seed 1337](../results/links/span-1337.json)
and [seed 1338](../results/links/span-1338.json). The table gives results
at xhigh. Higher is better for pairs. Lower is better for overrides.

| Measure | Fixed offsets | Shared detector |
| --- | ---: | ---: |
| Has a road to, correct pairs of 192 | 192 / 78 | 192 / 192 |
| Marks the way to, correct pairs of 192 | 0 / 0 | 0 / 59 |
| Does not lead to, overrides of 384 | 0 / 4 | 0 / 0 |
| Has a direct road leading to, correct pairs of 192 | 0 / 0 | 0 / 18 |
| Does not have a road to, overrides of 384 | 0 / 0 | 66 / 188 |

The shared detector learned to handle some longer phrases. It also
read many denials as positive edges. The [source labels](../results/links/span_offsets.json)
show 1,978 and 3,066 false edges on the long denials. Do not promote
this reader based on the shorter tasks.

## CPU cost

We timed 32 one-prompt calls per setting on two CPU threads with
`haru.gate_timing.measure`. Each prompt had 109 tokens. Route prompts
came from the eight-link split with both wording changes. English
prefixes came from the first 32 validation rows. Rotate the call order
and include the final token projection. Each entry in the
[timing file](../results/links/timing.json) reports the median time
and the median of latency ratios paired by prompt.

| Reader at xhigh | Routes, 1337 / 1338 | English, 1337 / 1338 |
| --- | ---: | ---: |
| Varied, fixed offsets | 1.028 / 1.025 | 1.043 / 1.013 |
| Shared detector | 1.009 / 1.026 | 1.016 / 0.990 |

The dense medians ranged from 48.6 to 50.0 ms. These small differences
can reflect timing noise. This measures one uncached prediction on this
CPU. It cannot predict GPU throughput or the cost of long generation.

## Training on longer statements and denials

We kept the same span reader, training count and graph order. We
expanded the pool of both affirmative and negative examples. See the
[1337](../results/links/longer-1337.json) and
[1338](../results/links/longer-1338.json) results. The bridge test used
unseen graphs and phrases. We checked all 384 prompts with the Sora
tokenizer. Each denial changes one token per fact from "a" to "no".

| Measure at xhigh | Original span reader | With longer examples |
| --- | ---: | ---: |
| Has a long bridge to, correct pairs of 192 | 0 / 0 | 192 / 189 |
| Has no long bridge to, overrides of 384 | 3 / 6 | 0 / 0 |
| Has a direct road leading to, correct pairs of 192 | 0 / 18 | 192 / 167 |
| Does not have a road to, overrides of 384 | 66 / 188 | 0 / 0 |
| Marks the way to, correct pairs of 192 | 0 / 59 | 173 / 191 |

On the bridge test, the new reader solved 0 / 0 pairs at none,
32 / 31 at low, 64 / 62 at medium and 128 / 126 at high. At xhigh,
it solved 64 / 63 of the 64 pairs with six or eight links. The longer
road wording still caused trouble. Seed 1338 solved just 16 of 32
eight-link pairs for that wording. A zero override count means the dense
prediction was preserved.

## Choosing between a real bridge and a denied bridge

This follow-up put both kinds of statements in one prompt. At each
step the same source named two destinations. We swapped "a" and "no"
only at the last fork. Every other token stayed in place. We checked
the token differences and the answers for all 192 pairs before scoring
the same frozen readers. See [1337](../results/links/choice-1337.json)
and [1338](../results/links/choice-1338.json).

| Effort | Correct pairs out of 192 with longer training phrases |
| --- | ---: |
| None | 0 / 0 |
| Low | 32 / 32 |
| Medium | 64 / 63 |
| High | 128 / 126 |
| Xhigh | 192 / 189 |

The five earlier readers each scored zero complete pairs at xhigh.
The last reader followed the stated destination even when each source
also had a denied alternative. Its pass limit determines the longest
route it can finish. These examples still use one fixed phrase and
single-token names. They do not measure general reading comprehension.

## Public tasks

We compared five readers at xhigh on HellaSwag, PIQA, ARC Easy and
ARC Challenge. Both seeds used the same 15,428 questions, 58,032
answer choices and 1,586,098 answer token positions. We checked each
candidate against the [saved dense scores](long_rate.md) on CPU, then
replayed the harness whenever any score changed. The CPU check required
agreement with the original dense score within 0.001 nats.

| Reader | Possible token positions | Changed choice scores | Changes in question correctness |
| --- | ---: | ---: | ---: |
| Route | 2 / 0 | 1 / 0 | 0 / 0 |
| Varied | 4 / 1 | 1 / 1 | 0 / 0 |
| Robust | 4 / 2 | 2 / 2 | 0 / 0 |
| Shared detector | 0 / 2 | 0 / 1 | 0 / 0 |
| Shared detector with longer examples | 1 / 1 | 1 / 1 | 0 / 0 |

All reported accuracy metrics matched the dense baseline. See the
first four readers for [1337](../results/links/public-1337.json) and
[1338](../results/links/public-1338.json), and the last reader for
[1337](../results/links/longer-public-1337.json) and
[1338](../results/links/longer-public-1338.json).

The reader almost never found a complete route in these tasks.
Keep it optional. A better route score alone cannot justify adding
it to the default Sora model. This check gives no leaderboard rank.
