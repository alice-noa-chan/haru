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
