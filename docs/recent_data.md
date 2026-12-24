# A separate 2026 English sample for Sora

Use a local slice of the [OpenBMB Ultra-FineWeb English HQ snapshot](https://huggingface.co/datasets/openbmb/Ultra-FineWeb/tree/b25e6334cba2092ddabd9e0ca108810dbe5a0b9f/data/ultrafineweb_l1_en_hq/CC-MAIN-2026-25).
The crawl dates run from June 5 to June 18, 2026. They do not
establish publication dates or factual accuracy. The
[dataset card](https://huggingface.co/datasets/openbmb/Ultra-FineWeb)
lists Apache 2.0. Source pages can carry separate rights and
restrictions. Keep raw content and local training files out of Git.

The selected JSONL contains 7,433 English records. It requires
language and quality scores of at least 0.90. The initial screen
excluded flagged personal information and checked the eight public
reference files. It compared text against the first 250,000 records
of each original source. These checks cannot rule out all sensitive
content, paraphrases or overlap with other benchmarks.

## Prepare local training and validation files

```sh
python -m haru.recent_data --source D:/datasets/sora-pilot-public/ultra-fineweb-2026-25-hq-p0001/english.jsonl --tokenizer runs/haru4-data/clean/tokenizer.json --exclude runs/haru4-data/exclude --output runs/recent-2026-25
```

Verify the snapshot and original tokenizer hashes before writing.
Repeat the Sora prompt and duplicate filters. Route each normalized
host to one split using a stable hash. Drop a leading www prefix.
Other subdomains remain distinct. Encode each document separately.
Discard incomplete windows, repeated windows and documents with
embedded control tokens. Store the first validation window for
each host as an index for later evaluation.

The output is separate from the original 100M-token pilot. Preparing
the files does not update any model or mix this text into training.
