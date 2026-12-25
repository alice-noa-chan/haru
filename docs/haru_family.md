# Korean base model comparison

Use the local FP32 releases with Transformers 4.57.1 and four CPU
threads. The command reads the v3 test files. It never submits scores or
loads a model from the network. IT checkpoints use chat prompts and are
outside this base model comparison.

```sh
python -m checks.haru_family haru v3_student v2 v3_teacher v3_pairshare v1_1 v1
python -m checks.haru_family haru_large
python -m checks.haru_family haru v3_student v2 v3_teacher v3_pairshare v1_1 v1 haru_large --report results/haru_family.json
```

Shuffle each file with seed 1337. Normalize to NFC, collapse whitespace
and take at most 240 characters per document. Keep 512 distinct story
passages and 128 textbook passages that every tokenizer reproduces exactly.
Condition on the first word and score the same remaining characters,
including the first space. Use BOS where the original model expects it.
Exclude padding and EOS. Divide total bits by total scored characters.
Lower bits per character (BPC) means better prediction of this text.
Earlier reports that include initial tokens and EOS use another protocol.

Each difference is Haru v4 minus the named model. The 95% interval
resamples whole paired passages 4,000 times with seed 1337. It describes
passage sampling, not variation from training again. Per-passage scores
stay under runs/family-comparison. Report only aggregate results and
hashes. The paired fact check uses the same 48 pairs and mean token log
probabilities as checks.story_quality. Both variants must be right.
These measures do not assess general intelligence or creativity. Training
budgets, corpora, tokenizers and distillation differ. Older training splits
may overlap the v3 test data. Do not infer an architecture effect.
