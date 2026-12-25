# Haru v4 student comparison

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
the loss and gradient isolation with `python -m unittest test_story_distill`.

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
