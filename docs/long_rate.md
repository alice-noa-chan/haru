# Does the higher AdamW rate last for 100M tokens?

Use both historical seeds, 1337 and 1338. Change only AdamW from
0.0008 to 0.0012. Keep Muon at 0.01. Use a fresh folder per seed.
The short pilot did not save optimizer states. Start again and check
that step 320 reproduces its loss. Save a copy of resume.pt at step
1,280 before resuming with the same settings and removing the stop flag.

```sh
python -m haru.v4_pilot --profile sora --data clean --output rate-1337 --seed 1337 --device cuda --batch 64 --updates 6104 --warmup 40 --eval-rows 1024 --muon-lr 0.01 --lr 0.0012 --checkpoint-every 320 --stop-after 1280
python -m haru.v4_pilot --profile sora --data clean --output rate-1337 --seed 1337 --device cuda --batch 64 --updates 6104 --warmup 40 --eval-rows 1024 --muon-lr 0.01 --lr 0.0012 --checkpoint-every 320 --resume
```

Compare validation NLL on the same first 1,024 rows at 20,971,520
and 100,007,936 targets. Keep the earlier 0.01 improvement threshold
on both seeds. Report every intermediate measurement. Check whether
normalized accuracy improves on both seeds before drawing conclusions
about question answering.

## Run the four public tasks on two machines

The local LM Evaluation Harness prepares all zero-shot requests.
Use the same tokenizer and the same local task data for both calls.
Only token pairs go into the compressed request file. The GPU machine
needs PyTorch, Sora source files, the tokenizer and the selected model.
It scores FP32 continuations with the same function as direct evaluation.
Move the scores back to the machine with the harness.

```sh
python -m haru.cached_eval --tokenizer clean/tokenizer.json --output requests.json.gz
python -m haru.answer_cache --model rate-1337/model.pt --tokenizer clean/tokenizer.json --requests requests.json.gz --output scores.json --device cuda
python -m haru.cached_eval --model rate-1337/model.pt --tokenizer clean/tokenizer.json --scores scores.json --output metrics.json
```

Use fresh score and result paths for each model. For a small check add
`--limit 8` to both harness calls. Replay checks the ordered token pairs,
model and tokenizer hashes. Each task stores one bit of normalized
correctness per document in ID order and a digest of document, prompt
and target identities. Compare these only when the identities match.
The final reports contain no question text. Keep input and score
caches private. These four tasks do not include ArithMark-4.

## Compare matching checkpoints

Pass two training folders with their original report and final weights,
followed by the two local harness reports. Use the historical rate first.
The last argument selects the score to tie in the conditional calculation.

```sh
python -m haru.rate_comparison eleven-muon-1337 rate-1337 old.json new.json comparison.json --target 15.52616
```

Each task uses a two-sided exact paired binomial test on questions
where correctness changed. Read the four tests as exploratory.
The two seeds share questions. Do not pool them as independent samples.
The target calculation holds the four public scores fixed.

## Check additional English text

Use the same 512 windows for all checkpoints. Exclude the first 1,024
validation rows, the first 2,688 shuffled indices, the topic probes and
the previous frequency holdout. These windows come from the original
validation corpus. Score in FP32 on CPU. Reuse the frequency bands
from the [short tests](schedule.md#frequency-check).

```sh
python -m haru.rate_holdout --data clean --plan plan-1337.json --model rate-1337/model.pt --output holdout.json
```

Pass a saved step-1,280 checkpoint in place of the final model for the
intermediate comparison. Only the original seed 1337 has a retained
checkpoint at that step. Use both seeds for the final comparison.

## Results after 20,971,520 training targets

Both runs reproduced the validation loss from their separate 320-step
pilots exactly. The [checked histories](../results/long_rate/step1280.json)
include the full training order hashes and the SHA-256 digests of the
saved checkpoints. Negative changes favor the higher rate.

| Update | Seed 1337 NLL change | Seed 1338 NLL change |
| ---: | ---: | ---: |
| 320 | -0.065731 | -0.066571 |
| 640 | -0.022500 | -0.038491 |
| 960 | -0.012347 | -0.028868 |
| 1,280 | -0.006279 | -0.016106 |

At step 1,280 the losses moved from 3.824049 to 3.817769 and from
3.850380 to 3.834274. Only seed 1338 cleared the 0.01 threshold.
The advantage narrowed at every measurement on both seeds.

On the additional 131,072 targets, seed 1337 improved on 300 of 512
windows. The mean change was -0.008242 with paired standard error
0.003267. The least frequent tokens had the largest loss reduction
at 0.022967, but 55 fewer correct top predictions. The total number
of correct predictions fell by nine. No matching intermediate weights
were available for the historical seed 1338.

## Public controls from the original 100M-token models

A local check with eight questions per task gave identical metrics in
direct and cached modes. We then used the full 15,428 questions. All
four normalized accuracy counts on seed 1337 matched the
[previous CPU evaluation](../results/v4_100m_benchmark.json) exactly.
We used LM Evaluation Harness 0.4.9 with no examples in the prompt and
scored batches of 16 answers on the T4 in FP32.

| Task | Questions | Correct, [1337](../results/long_rate/old-1337.json) | Correct, [1338](../results/long_rate/old-1338.json) |
| --- | ---: | ---: | ---: |
| HellaSwag | 10,042 | 2,741 | 2,686 |
| ARC-Easy | 2,376 | 799 | 789 |
| ARC-Challenge | 1,172 | 246 | 253 |
| PIQA | 1,838 | 988 | 988 |

These are public benchmark splits. Some questions have appeared in
earlier development samples. We compare all final checkpoints without
selecting a model on individual questions.

## Final results for seed 1337

After 100,007,936 targets, the main validation NLL went from 3.421679
to 3.422130. The higher rate first fell behind at update 3,520 and the
ordering changed several more times. The [full comparison](../results/long_rate/comparison-1337.json)
contains all 20 measurements, including the final evaluation.

| Task | Correct at 0.0008 | Correct at 0.0012 | Fixed | Lost | Paired p |
| --- | ---: | ---: | ---: | ---: | ---: |
| HellaSwag | 2,741 | 2,720 | 410 | 431 | 0.490 |
| ARC-Easy | 799 | 794 | 140 | 145 | 0.813 |
| ARC-Challenge | 246 | 240 | 56 | 62 | 0.645 |
| PIQA | 988 | 976 | 117 | 129 | 0.483 |

The [new model](../results/long_rate/new-1337.json) fixed 723 answers
and lost 767. All four changes were small relative to the number of
answers that changed. Holding the public scores fixed would require
71.64% on ArithMark-4 to tie the reference score, up from 69.58%.

The additional English sample moved from 3.412726 to 3.411790 with
paired standard error 0.002465 for the change. In the least frequent
group, the higher rate increased loss by 0.008777 at the end of training.
Its early advantage in that group did not last.
