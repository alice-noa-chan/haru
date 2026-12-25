# Local Haru prompt comparison

## Observed outputs

The [fixed panel results](../results/haru_prompt_metrics.json) cover
504 continuations. Each v4 model used its own reviewer trained for 120
updates with four replayed windows per update. The ordinary and student
reviewers saw 53,303 targets each. The Large reviewer saw 48,998. These
weights are local and separate from the original Transformers folders.

| Model | Repeated spans with review off | Correct mentions out of 24 | Stories changed at xhigh | Probes changed at xhigh |
| --- | ---: | ---: | ---: | ---: |
| v2 | 43/277 | 3 | N/A | N/A |
| v3 Student | 14/235 | 1 | N/A | N/A |
| v3 Teacher | 1/279 | 2 | N/A | N/A |
| Haru v4 | 0/263 | 0 | 0/4 | 2/24 |
| v4 Student | 5/263 | 0 | 4/4 | 17/24 |
| v4 Large | 0/277 | 3 | 3/4 | 4/24 |

No model named both correct objects in any swapped pair. The number of
correct mentions stayed flat at all five budgets for each v4 model.
In the river scene, Large introduced a bridge despite the prompt ruling
one out. Eight review passes still left a bridge in the story. In the
strawberry scene, Large preserved the promise to wait. Four openings
cannot establish a general improvement in creativity or reasoning.

## Fit a local reviewer

Use the original dense checkpoints under runs. A positive effort needs
a separate review module. The released tokenizer and base tensors stay
unchanged. The existing pilot reviewer belongs to a different checkpoint.

After a full training pass, the default unused-row sampler cannot supply
another review set. Use the explicit training replay option. It checks
the original shuffle hash and draws without replacement only from rows
used in the base training schedule. Neither validation nor test rows
enter the reviewer fit.

```sh
python -m haru.train_reasoning --profile haru --base runs/haru-main/best.pt --data runs/haru-v4-screened --output runs/prompt-review/haru --updates 120 --batch 4 --seed 42 --replay-train
```

For the student, use the same profile and tokenizer with
runs/haru-student/best.pt and a distinct output folder. For Large, use
the haru_large profile, runs/haru_large-main/best.pt and runs/haru-screened.
The loader checks the base and tokenizer hashes before applying the
review weights. A short review fit is experimental.

For fixed efforts, the local generator caches the keys and values of
each extra pass separately. Adaptive stopping still recomputes the
prefix. Use `--no-cache` to check a prompt without incremental decoding.

## Compare a prompt

Use the evaluation environment with Transformers 4.57.1. Repeat
`--prompt` to generate more than one story. The output contains the
input and the exact new text, including incomplete endings. A limit
stop means the generation budget ran out.
The console prints the prompt, continuation, token count and stopping
reason. Add `--json-lines` for machine-readable output.

```sh
python -m checks.prompt_compare --models v3_student haru haru_student haru_large --efforts none low medium high xhigh --prompt "달빛이 창문을 두드리자" --max-new-tokens 48
```

The v1 to v3 base models run once with their original configuration.
For v4, none uses only the original model. Low, medium, high and xhigh
run 1, 2, 4 and 8 fixed hybrid review passes. The code always chooses
the most probable non-padding token. It never samples or reranks.

Omit the prompt to use four fixed openings. Add `--probe` to also
generate 12 tokens each for 24 object recall prompts. Count a hit
when the correct object appears in the first 16 stripped characters
and the other object does not. Both swapped variants must pass for a
pair to count. This is a literal mention check. It cannot detect
negation or evaluate originality. Save the raw results with
`--output runs/my-comparison.json`. Existing files are protected.

## Reproduce the fixed panel

After fitting each reviewer, run the following commands in a new
output directory. Use the existing base releases for the older models.
Each section in the Markdown report groups outputs only when their text
matches. The JSON file keeps every individual result.

```sh
python -m checks.prompt_compare --models v2 v3_student v3_teacher haru haru_student haru_large --efforts none low medium high xhigh --probe --output runs/prompt-panel.json
python -m checks.prompt_report runs/prompt-panel.json --output runs/prompt-panel-results
```

The repetition measure counts repeated 10-character spans within each
of the four continuations. Remove whitespace and use at most the first
80 characters per answer before counting. The ratio uses the total
number of spans as the denominator. Interpret it alongside the text.
A short or irrelevant answer can still have no repeats.
