# Korean source and vocabulary checks

The [commands](korean_sources.md) compare local data candidates. No
model training started. We kept the story tokenizer, packed files and
existing model checkpoints unchanged. The test files stayed closed.

## What was wrong with the original rules?

The [original audit](../results/korean_original.json) covers 4,099,541
training and 24,216 validation records across five sources. No complete
validation text occurred in training. The generated rule source had
3,162 repeated training records and 110 repeated validation records.
The original audit therefore returned a failure status.

The [candidate preparation report](../results/rule_candidates.json)
records particle changes on 32,563 training and 2,106 validation prompts
before deduplication. For example, `사과이` became `사과가`. Matching
uses the generator's finite noun lists. The check preserves answers,
verifies text and message consistency and rejects conflicting answers.
It does not guarantee natural Korean or correct reasoning in every row.

The [second full audit](../results/korean_candidates.json) used the
corrected rules and the original files for the other four sources.
All source hashes matched the intended files. There were zero repeated
documents under the NFC and whitespace check, zero complete matches
to the 357 evaluation prompts, zero empty records and zero reserved
token strings. This scan does not establish permission to use the
data, age suitability, privacy or freedom from near duplicates.

| Candidate source | Training documents | Validation documents |
| --- | ---: | ---: |
| Stories | 1,983,123 | 10,103 |
| Textbooks | 236,473 | 1,193 |
| Wiki | 508,487 | 2,565 |
| Web | 1,271,458 | 6,355 |
| Rules | 96,838 | 3,890 |
| Total | 4,096,379 | 24,106 |

## Does a broader vocabulary help?

The [vocabulary trial](../results/korean_tokenizers.json) uses the same
16,384 entries in each vocabulary and the same 256 validation texts per
source. Both new tokenizers were fit on training documents only. The
story arm used 2,388,045 characters and the mixed arm used 2,392,185.
All three tokenizers decoded every sampled text exactly. This comparison
uses the original rule files with repeated validation texts skipped.

| Validation source | Existing pilot | New story vocabulary | Mixed vocabulary | Mixed vs new story |
| --- | ---: | ---: | ---: | ---: |
| Stories | 25,745 | 25,772 | 27,463 | +6.6% |
| Textbooks | 303,431 | 304,672 | 175,121 | −42.5% |
| Wiki | 589,904 | 593,654 | 418,005 | −29.6% |
| Web | 1,119,601 | 1,127,331 | 839,017 | −25.6% |
| Rules | 29,840 | 29,774 | 23,942 | −19.6% |

Each cell counts tokens in the sampled texts. The mixed vocabulary
costs more tokens on the primary story task. Keep it as a separate
candidate for a broader corpus. Equal vocabulary size does not make
token IDs interchangeable. A different tokenizer needs its own
weights, packed files and evaluation on identical raw text.

## How much data is available?

The [training volume estimates](../results/korean_budget.json) use
2,048 randomly selected training documents from each candidate source.
Each row shows millions of tokens for one pass. These figures include
the revised rules. Unlike the validation comparison above, this study
uses the existing pilot and the mixed tokenizer over a random sample
of the entire training split.

| Source | Pilot | Mixed | Share with mixed vocabulary |
| --- | ---: | ---: | ---: |
| Stories | 201.9 | 213.9 | 7.6% |
| Textbooks | 284.4 | 164.9 | 5.8% |
| Wiki | 664.3 | 468.2 | 16.6% |
| Web | 2,688.1 | 1,970.6 | 69.8% |
| Rules | 6.4 | 5.8 | 0.2% |
| Total | 3,845.0 | 2,823.3 | 100% |

The estimated standard errors are 202.7 million tokens for the pilot
and 158.4 million for the mixed vocabulary. The paired difference
is a reduction of 1,021.7 million with a standard error of 44.8 million.
Long web documents account for most of the uncertainty. For comparison,
the [exact pilot story count](dense_checks.md#full-local-korean-story-data)
was 202.25 million. Sampling can miss rare long documents, so use
actual packed row counts for a final schedule.

Feeding every document once would make web text dominate by token
count. For example, a hypothetical 50% story share would allow about
428 million total tokens with the mixed vocabulary before repeating
stories. The 50% character share used to fit the vocabulary does not
set training weights. No five-source training mix has been selected.
