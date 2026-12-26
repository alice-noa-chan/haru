# Haru v4 student comparison

## Result

Keep ordinary Haru as the default for Korean stories. Both runs used
19,358,528 parameters and 217,614,029 prediction targets. Their initial
validation loss was identical at 9.101953. Both selected the checkpoint
at update 30,985. The student had lower validation loss at the first
13 checks. The ordinary model had lower loss at all 18 later checks.

![Validation loss differences across 31 checks](../results/haru_student_curve.svg)

| Measure | Ordinary Haru | Distilled student |
| --- | ---: | ---: |
| Perplexity on 9,078 reserved stories | **6.3912** | 6.7157 |
| Bits per character on 512 story excerpts | **0.9289** | 0.9516 |
| Bits per character on 128 textbook excerpts | 5.9528 | **5.8168** |
| KoBEST mean accuracy across five tasks | **45.75%** | 44.89% |
| Both facts correct out of 48 pairs | 0 | 0 |
| Pairs with an unchanged answer | 47 | 48 |
| Training loop time | 915.5 s | 1,629.8 s |
| Wall time including checks | 15m 45s | 27m 45s |

The student's held-out perplexity was 5.08% higher. Ordinary Haru
assigned higher probability to the continuation in 374 of 512 test
stories. The student's story BPC rose by 0.0227 with a paired 95%
interval from 0.0194 to 0.0260. Textbook BPC fell by 2.28%. Both
models still scored much worse on textbooks than v3 Student.

The [KoBEST scores](../results/haru_kobest.json) use all 4,561 examples.
The student's mean was 0.87 percentage points lower before rounding.
The largest drop was on HellaSwag, from 29.6% to 26.4%. Both overall
scores were close to the 45% random baseline.

The timing comparison uses two separate RTX 5090 rentals. It excludes
the cost of training Large. Both models use the same architecture at
inference. The comparison uses one seed and a fixed 50% teacher weight
at shared boundaries. It does not establish whether reducing that weight
later in training would help. A useful follow-up would keep the original
labels alone after the early part of training.

See the [matched runs](../results/haru_student_comparison.json) and
[test results across versions](haru_family.md). The local student export
passed the same offline checks as ordinary Haru on Transformers 4.57.1
and 5.12.1.

## Method

The teacher is the selected Large checkpoint. The student starts from
the same seed as the ordinary 19,358,528-parameter Haru run. It has the
same model, 8,192-token vocabulary, schedule, training order and true
labels. Large has a 16,384-token vocabulary. The first 8,192 entries and
the complete student merge list are identical in the two BPE models.

The data check expands each extra teacher token into student IDs. It
requires exact equality with the student story. Match predictions only
after both decoders have read the same prefix. For example, if Large
reads one token where Haru reads three, the prediction after that token
supervises the prediction after the third Haru token. The first two
student predictions still learn from their original labels.

At a shared boundary, apply temperature 2 to the teacher logits. Sum
the probabilities of all tokens whose first student token is the same.
Use the v3 mixture of 50% cross entropy and 50% KL divergence multiplied
by the squared temperature. Other positions use full cross entropy.
Average over non-padding student targets. Include the EOS target. Keep
the teacher frozen. This projection preserves the first-token marginal
of the softened teacher. It does not predict the internal continuation
of a token or make the two tokenizers equivalent.

The full alignment check matched 1,983,015 training windows. Another
26 windows belong to split stories and use only original labels. All
10,102 validation stories matched. Checkpoint selection and evaluation
use ordinary token loss without teacher scores. Test token matching,
the loss and gradient isolation with `python -m unittest tests.test_story_distill`.

Use `python -m checks.student_story --device cpu` for a local gradient
check with two long windows and no updates. The alignment scan reads
4,096 rows at a time. On a BF16 GPU, run
`python -m checks.student_story --execute`. It checks the 64 longest
windows, runs the matched schedule and
evaluates the selected student. The output is runs/haru-student. This
keeps the original Haru run intact. A recovery run adds `--resume` and
checks the teacher hash, projection, temperature and mix in the saved
identity. The student needs no teacher for evaluation or inference.

Run `python -m checks.haru_family haru_student` to score the same
test panels. Use `python -m haru.export_story haru_student --dataset OWNER/NAME`
with the original source credit for a separate haru_4_student folder.
The checkpoint and report must agree about the teacher. Do not reuse
the continuation report produced before the student existed.

Run `python -m checks.student_comparison` after both runs. It checks the
initial validation loss, model, data hashes, shuffled order, optimizer
schedule, runtime and precision. The learning curve uses matched
validation checkpoints. The final comparison uses the selected weights
on 9,078 separate stories. A negative loss difference favors the student.
The timing ratio includes teacher inference in the student training loop.
