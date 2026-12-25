# Korean base model comparison

For a separate experiment using the frozen Large model, see the
[Korean extractive reader and its limits](span_memory.md).
The [mixed-domain output layer](domain_adapter.md) also uses these exact
test passages to measure the tradeoff between textbooks and stories.

## Results on shared passages

Lower BPC means better prediction. A fact pair counts only if both
answers are correct. The last column counts pairs where the answer
stayed the same even though the correct answer changed.

| Base model | Parameters | Story BPC | Textbook BPC | Correct pairs / 48 | Unchanged / 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1.0 | 6,793,363 | 1.1707 | 6.9914 | 0 | 48 |
| v1.1 | 11,634,459 | 1.0939 | 6.4614 | 0 | 48 |
| v2.0 | 16,983,213 | 1.2706 | 1.5040 | 0 | 48 |
| v3 Student | 13,688,705 | 1.0606 | 1.4299 | 1 | 46 |
| v3 PairShare | 13,688,705 | 1.0616 | 1.4277 | 1 | 45 |
| v3 Teacher | 30,997,377 | 0.9640 | **1.2817** | 2 | 43 |
| Haru v4 | 19,358,528 | 0.9289 | 5.9528 | 0 | 47 |
| Haru Student v4 | 19,358,528 | 0.9516 | 5.8168 | 0 | 48 |
| Haru Large v4 | 98,752,000 | **0.8922** | 5.7462 | 2 | 46 |

Haru v4 predicted the continuation better on 500 of 512 stories against
v3 Student and 383 against v3 Teacher. Its mean story BPC fell by 12.4%
and 3.6% respectively. The paired difference against Teacher was -0.0350
BPC with a 95% interval from -0.0397 to -0.0303. Large reduced story BPC
by another 4.0% relative to Haru v4. On textbooks Haru v4 used 4.16 times
as many bits per character as v3 Student. All v4 runs used stories alone.
See the [matched student comparison](haru_student.md) for the cost and
effect of using Large as the teacher.

The [full results](../results/haru_family.json) include model and passage
hashes. The 512 normalized story excerpts had no exact prefix matches in
1,983,123 training or 10,103 validation records from the v4 source.
This check does not exclude paraphrases. Replaying the original 64 full
stories with BOS and EOS reproduced 0.87184 for v3 Teacher and 1.14675
for v2. The table above uses a different set of excerpts and excludes EOS.

## Reproduce the comparison

Use the local FP32 releases with Transformers 4.57.1 and four CPU
threads. The command reads the v3 test files. It never submits scores or
loads a model from the network. IT checkpoints use chat prompts and are
outside this base model comparison.

```sh
python -m checks.haru_family haru v3_student v2 v3_teacher v3_pairshare v1_1 v1
python -m checks.haru_family haru_large haru_student
python -m checks.haru_family haru v3_student v2 v3_teacher v3_pairshare v1_1 v1 haru_large haru_student --report results/haru_family.json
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

## KoBEST zero-shot accuracy

These [local results](../results/haru_kobest.json) cover all 4,561
examples. The values are percentages. Repeating the v2 run reproduced
all five previously reported scores at the original precision.

| Base model | BoolQ | COPA | HellaSwag | SentiNeg | WiC | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random choice | 50 | 50 | 25 | 50 | 50 | 45 |
| v2.0 | 50.71 | 52.90 | 31.40 | 50.88 | 48.81 | 46.94 |
| v3 Student | 50.36 | 51.30 | 30.20 | 56.42 | 48.81 | 47.42 |
| v3 Teacher | 49.64 | 52.00 | 31.40 | 57.18 | 48.81 | 47.81 |
| Haru v4 | 50.21 | 50.70 | 29.60 | 49.37 | 48.89 | 45.75 |
| Haru Student v4 | 50.50 | 49.10 | 26.40 | 49.62 | 48.81 | 44.89 |
| Haru Large v4 | 50.21 | 51.10 | 29.40 | 52.90 | 48.81 | 46.48 |

Use lm-eval 0.4.9 with Transformers 4.57.1. Keep the five test files
from [KoBEST v1](https://huggingface.co/datasets/skt/kobest_v1/tree/a5ea15e3ac77ed694b79f6204eb31889a2ba989f)
locally as `boolq.jsonl`, `copa.jsonl`, `hellaswag.jsonl`,
`sentineg.jsonl` and `wic.jsonl`. The source files are named
`<task>/test.jsonl`. The evaluator checks the hashes and example counts.
It uses the installed harness prompts, choices and raw accuracy. The
local files replace network dataset loading. No samples are published.

Run `python -m checks.kobest_local MODEL_FOLDER TEST_FOLDER OUTPUT.json`.
The model folder must contain the original tokenizer and matching
safetensors. The harness supports CFRD, Haru Dense and Haru v4.
Each task has the same weight in the mean. Four tasks have two choices
and HellaSwag has four. The mean random baseline is 45 percent. Small
departures from that number do not establish reasoning ability.
