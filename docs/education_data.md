# Reuse high-scoring local FineWeb-Edu text

Use the existing [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
shard. The source uses ODC-By 1.0 and the [Common Crawl terms](https://commoncrawl.org/terms-of-use).
Keep the source attribution and per-page rights in mind for any
future release. The shard contains older crawls through 2023.
The [June 2026 sample](recent_data.md) is separate.

```sh
python -m haru.education_data --nuri D:/datasets/nuri/prepared/sha256/32dfb5378139e08474bf3a30a1f0faf2605dd272463acbae836f722bec9d201e.jsonl --fineweb runs/haru4-data/fineweb.parquet --source D:/datasets/sora-pilot-public/ultra-fineweb-2026-25-hq-p0001/english.jsonl --pilot runs/haru4-data/clean --recent runs/recent-2026-25 --exclude runs/haru4-data/exclude --output runs/education-extra
```

Verify all three original source hashes. Replay the two interleaved
pilot prefixes and require every filter count to match. Skip those
FineWeb rows. Select English documents with an integer education
score of at least four and a language score of at least 0.90.
These are automated estimates. They cannot establish factual accuracy.

Reuse the pilot document fingerprints, add the June sample and
check the eight public reference files again. Also reject exact
257-token windows from either earlier sample, including validation
windows. Keep the same host split and Sora tokenizer as the June
sample. The old pilot split was based on document fingerprints.
Hosts may therefore overlap with the old pilot. No additional Nuri
stories, instruction examples or evaluation labels enter this corpus.

## Local yield

Of 74,658 selected documents, the filters excluded 1,110 for
prompt overlap, 356 for duplicate or similar text and 61 for
length. Another 5,224 contributed no new complete window. The
[verified counts and hashes](../results/corpus/education-extra.json)
cover 65,451 training documents and 2,456 validation documents.
These contributed 80,676,864 training targets and 2,850,560
validation targets to the [combined sample](extra_data.md).
