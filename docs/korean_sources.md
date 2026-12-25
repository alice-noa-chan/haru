# Korean data candidates

The existing story run uses only stories. The local v3 archive also
contains textbooks, wiki articles, web pages and generated rule examples.
Inspect all five sources together before choosing a mix. Leave test
files closed. The following command reads training and validation files
and writes only counts and fingerprints to the report.

```sh
python -m checks.korean_sources --workers 3 --output runs/korean-source-scan.json
```

The scan looks for complete normalized evaluation prompts, empty records,
reserved tokens, wrong labels and exact document duplicates. It compares
NFC text with all whitespace removed. SHA-256 fingerprints go to temporary
files in 32 partitions so a full copy of the index need not fit in RAM.
It reads validation first when resolving duplicate ownership. Within a
split the order is stories, textbooks, wiki, web and rules. Each later
copy counts once against the first occurrence. A report with findings
is written before the command exits with a failure status.

The scan counts text characters and UTF-8 bytes before normalization.
It cannot establish use rights, identify every paraphrase, detect all
personal information or determine whether the content suits children.
Legacy tokenizer counts cannot predict the exact size with a new vocabulary.

## Vocabulary comparison

```sh
python -m checks.korean_tokenizers --tokenizer runs/haru-100m-sample/tokenizer.json --output runs/korean-vocab-study
```

Keep the pilot vocabulary as a reference. Fit two fresh vocabularies
of the same size with a budget of 2.4 million characters each. One uses
only stories. The other reserves 50% for stories, 20% for textbooks
and 15% each for wiki and web. These proportions are an experiment.
The existing training mix and tokenizer stay unchanged.

Each quota uses whole documents and must reach 99.5% of its target.
Both new arms exclude all eligible validation fingerprints, remove
repeated training documents and skip full prompt matches and reserved
tokens. Measure the first 256 eligible unique validation documents per
source, including generated rules that neither new tokenizer practiced.
The report verifies exact decoding and records input hashes, token
counts and rows at width 256. A prefix sample may reflect file order.
It does not measure language quality or prove a full-corpus token count.

## Prepare rule candidates separately

```sh
python -m haru.rule_candidates --output runs/rule-candidates
python -m checks.korean_sources --rules runs/rule-candidates --workers 3 --output runs/korean-candidate-scan.json
```

The original rule archive remains unchanged. The command checks that
the text, chat messages and answer agree. It corrects Korean particles
only on complete words from the known template vocabulary. It then
deduplicates the corrected prompts, giving validation priority. Two
different answers to the same normalized prompt stop publication.
The report counts changed prompts before deduplication and the retained
examples in each task. This is a separate development set. Do not
compare its scores directly with the original validation scores.
The second command reads both candidate splits alongside the four
original sources. It repeats the full overlap scan across all five.

## Estimate the token budget

```sh
python -m checks.korean_budget --rules runs/rule-candidates --audit runs/korean-candidate-scan.json --pilot runs/haru-100m-sample/tokenizer.json --mixed runs/korean-vocab-study/mixed.json --output runs/korean-budget.json
```

The estimate uses a uniform sample of 2,048 training documents per
source without replacement. It checks every file against the audit.
Each tokenizer sees the same sampled documents. The total is the
sample mean length times the number of documents in that source.
The reported standard error includes the finite population correction.
For differences it uses the paired document lengths. These are estimates
of token volume only. They do not measure validation performance or
account for filtering that might still be necessary before use.
The report also estimates the number of 256-target rows when documents
stay separate. It counts sampled documents longer than 2,048 tokens.
It adds source totals and combines independent sampling errors in
quadrature. The totals assume one pass over each source, with no
oversampling or source weights.
