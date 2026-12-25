# Haru

Haru is the shared decoder architecture and the name of our Korean story
model. **Haru v4** targets children's stories. **Sora v1** targets general
English. **Haru** stays below 20 million parameters. The separate
**haru_large** model has 98,752,000 parameters. The [training command](docs/main_story.md)
defaults to Haru. The models have independent tokenizers,
training runs and release weights. The [Sora research log](V4.md) covers
the English experiments previously called v4. Both Korean base models
finished their [first full runs](docs/main_story.md#completed-runs).
Their [Transformers exports](docs/haru_v4_export.md) are local. See the
[comparison with earlier Haru models](docs/haru_family.md).
The [three-epoch Large candidate](docs/large_continuation.md) has
98,761,216 parameters. Its reserved story perplexity fell from 6.70 to
6.12. It still solved both variants in only 2 of 48 fact pairs.
Two local Large experiments add a [mixed-domain output layer](docs/domain_adapter.md)
and a [Korean phrase reader](docs/span_memory.md). Both are optional. The
existing base checkpoints and Transformers exports do not include them.
The [scaling review](reports/Haru%20언어모델%20확장%20연구.md) explains the
evidence behind the [matched gate trial](docs/gate_scaling.md) and the
[width-controlled normalization study](docs/peri_scaling.md).
The [matched distillation run](docs/haru_student.md) kept the small
model size fixed. Ordinary Haru had lower story perplexity than the student.
See [model profiles and training data](docs/models.md) for the shared
architecture, independent release names and the larger sizing study.
The [checks before a large run](docs/dense_checks.md) cover the two
100M data samples, the CPU backward pass and the limits of the story pilot.
The [full local story audit](docs/dense_checks.md#full-local-korean-story-data)
counts 202 million training targets with the haru_large vocabulary.
The [Haru v4 plan](results/haru_v4_main_plan.json) counts 217.6 million
targets with the original Haru vocabulary. The [goal order experiment](docs/goal_order.md)
tests whether a former intention can override the current request.
The [Korean data comparison](docs/korean_results.md) covers the original
and corrected rule files, vocabulary costs and estimated source shares.
The [full context check](docs/dense_checks.md#full-context-on-real-text)
uses 2,048 real prediction targets without updating any weights.
The [optional reasoning module](docs/models.md#optional-reasoning) supports
five effort levels. The [two-seed check](V4.md#optional-review-on-a-frozen-dense-model)
found no gain on paired questions. The default remains dense.
See the [pretraining experiments](docs/pilot_results.md) for data mix,
retrieval, word order, negative controls and optional story batching.
The [review experiments](docs/intervention_results.md) measure when
to accept a suggestion, how many passes to run and which layer to use.
The [joint training comparison](docs/joint_results.md) separates what
the dense model learns from what the reviewer changes at inference.
The [block-seven tests](docs/auxiliary_results.md) improved early
predictions but hurt final loss at weight 0.1. The
[overfitting check](docs/generalization.md) compares training windows
with three validation sources, including the
[additional English sample](docs/extra_data.md).
The [follow-up data mix tests](docs/fresh_results.md) compare two
training draws and repeat the scoring after removing validation
windows that shared phrases with the original pilot training data.
In the [192-update comparison](docs/long_mix_results.md) the half
mix reduced loss on two web samples. The original peer showed no
consistent loss gain across seeds.
The [Sora decision](docs/pilot_decision.md) summarizes 84 short runs
and [two longer pilots](docs/long_rate.md). Keep the original AdamW
rate of 0.0008 after testing both seeds on 15,428 public questions.
The [optional link reader](docs/links.md#generate-one-answer) can
follow up to eight stated links. In the [two-seed tests](docs/link_results.md)
it solved controlled route questions and left public accuracy unchanged.
The [English context reviewer](docs/context_review.md#try-it-on-a-sora-prompt)
adds 289 parameters. It [improved English next-token prediction](docs/context_results.md)
on both seeds but increased repeated phrases during greedy generation.
The [optional peer](docs/peer.md#generate-with-the-peer) predicts
over the full vocabulary and can decline a change. The
[peer results](docs/peer_results.md) show small gains on tokens missing
from the prefix and mixed results on English overall.
The [optional depth router](docs/peer_route_results.md) can skip the
peer entirely. It reduced CPU time compared with fixed peer passes
but did not consistently improve quality over dense inference.
The [candidate reviewer](docs/candidate_results.md) compares the
16 leading guesses using recent tokens, distant tokens and three
earlier layers. It adds 1,250 parameters. Keeping separate probability
totals for new and repeated tokens reduced errors on first occurrences.
The [optional value rules](docs/value_review.md#generate-with-a-fitted-rule)
can request a second look at selected positions. The
[two-seed comparison](docs/value_results.md) found a small reduction
in token loss and no consistent improvement on public questions.

<p align="center">
  <img src="assets/haru.png" alt="Haru character" width="420">
</p>

<p align="center"><strong>Haru</strong> — the character representing Haru in the model family.</p>

**Haru v3 is the current story release**, with separate 13.69M student non-IT
and IT models, plus 30.99M self-trained teachers. The v3 dense decoder uses full
causal attention and an incremental KV cache. The earlier v1/v2 CFRD models
are legacy releases preserved for research and reproducibility.

For plain children's-story continuation, start with **student non-IT**. The
student IT model uses a chat template and remains an experimental comparison;
it still loses story facts and generalizes poorly on unseen instruction forms.

| Current v3 model | Parameters | Hugging Face |
|---|---:|---|
| Student non-IT (default for continuation) | 13,688,705 | [haru_3-student-base](https://huggingface.co/alice-noa-chan/haru_3-student-base) |
| Student IT | 13,688,705 | [haru_3-student-chat](https://huggingface.co/alice-noa-chan/haru_3-student-chat) |
| PairShare8-r48 experimental student non-IT (unselected) | 13,688,705 | [haru_3-student-pairshare-base](https://huggingface.co/alice-noa-chan/haru_3-student-pairshare-base) |
| Teacher non-IT | 30,997,377 | [haru_3-teacher-base](https://huggingface.co/alice-noa-chan/haru_3-teacher-base) |
| Teacher IT | 30,997,377 | [haru_3-teacher-chat](https://huggingface.co/alice-noa-chan/haru_3-teacher-chat) |

All listed repositories include FP32 weights, MIT licensing and usage examples.
See [student IT usage](#student-it-usage), [completed student evaluation](#completed-experimental-students),
and the [v3 release](https://github.com/alice-noa-chan/haru/releases/tag/v3.0.2-students).

Haru v2.0 is the earlier 17.0-million-parameter release and the first Haru to
score above chance on KoBEST. v1.1 (11.6M) and v1.0 (6.8M) remain available.
v2.0 runs at recurrent depth 6 only; v1.1 and v1.0 also support depths 2 and 4.
See [Recurrent depth](#recurrent-depth) for why that changed.

- GitHub: [alice-noa-chan/haru](https://github.com/alice-noa-chan/haru)
- Teacher v3 non-IT: [alice-noa-chan/haru_3-teacher-base](https://huggingface.co/alice-noa-chan/haru_3-teacher-base)
- Legacy model v2.0: [alice-noa-chan/haru_2](https://huggingface.co/alice-noa-chan/haru_2)
- Legacy model v1.1: [alice-noa-chan/haru_1.1](https://huggingface.co/alice-noa-chan/haru_1.1)
- Legacy model v1.0: [alice-noa-chan/haru](https://huggingface.co/alice-noa-chan/haru)
- Collection: [Haru model family](https://huggingface.co/collections/alice-noa-chan/haru-6abb683d0a8b9677162d7704)
- Demo Spaces were retired at the owner's request; model weights remain available.

Haru is a research prototype for story continuation. Base models are non-IT;
v3 also provides separate story-focused IT checkpoints. These experiments do not
establish reliable factual assistance.

## Haru v3 teacher and student research

Teacher base training completed at 2,000,027,648 tokens. Its selected best
checkpoint scored story BPC **0.872**, versus **1.147** for v2 on the same 64
test stories at context 512. The teacher has 30.99M parameters and a different
training mix, so this does not establish a small-student or architecture-only
improvement. Fixed continuations repeat less but still lose objects, promises
and event causes. See the [teacher evaluation](results/teacher_base_evaluation.json).
The FP32 teacher base is available at
[alice-noa-chan/haru_3-teacher-base](https://huggingface.co/alice-noa-chan/haru_3-teacher-base)
under the MIT license, with independent Transformers loading and generation examples.
It is a **non-IT** continuation model. Teacher IT and the experimental compact
students are now available in separate repositories after completed training and evaluation.

The teacher has 16 layers, width 384, FFN width 960, six query heads and two KV
heads. It uses GQA, RMSNorm, QK RMSNorm, RoPE, SwiGLU, an input-dependent sigmoid
attention-output gate, tied input/output embeddings, and Korean surface features.
Context length is 1,024 tokens and vocabulary size is 12,000.

```bash
python -m pip install "torch>=2.6" "transformers==4.57.1" sentencepiece safetensors
```

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "alice-noa-chan/haru_3-student-base"  # Use haru_3-teacher-base for the larger teacher.
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()
prompt = "작은 마을에 사는 토끼는 길에서 반짝이는 단추를 발견했어요."
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=904)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        repetition_penalty=1.08,
        use_cache=True,
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

The loading and generation wrapper is verified with Transformers 4.57.1 and
5.17.0. Use the latest model repository revision if an older cached implementation
raises `all_tied_weights_keys`.

The example runs on CPU. For GPU inference, move both `model` and `inputs` to
`"cuda"` before generation. Input plus generated length must fit 1,024 tokens.

The new implementation provides three initial full-attention decoder designs
under 18M parameters for **Korean children's-story continuation**. The final
equal-budget student comparison evaluated two 13.69M candidates. It trains its own
larger teacher and saves separate base/chat checkpoints. This decoder is not
recurrent; "recurrent" describes the earlier CFRD line. The new models are
now trained and evaluated, including two equal-budget 13.69M student candidates. See [TRAINING.md](TRAINING.md) for the
data layout, commands to run on your own GPU, resume behavior, and evaluation.

The experimental student **PairShare8-r48** keeps eight independent attention
layers, shares each SwiGLU FFN across an adjacent pair, and adds a rank-48
linear residual adapter per layer. Its 13,688,705 parameters exactly match an
independent Gated8 control with FFN width 512. Both are opt-in implementations;
CPU correctness checks and equal-budget story-quality comparisons are complete. The existing 17.82M Gated8 remains a baseline.

Both 13.69M candidates completed 500,039,680 distillation tokens. Teacher IT
and selected-student IT each completed 10,092,544 tokens. See
[student progress](results/student_progress.json) and the completed results below.

The public training entry point is `python train.py`. It reads prepared data
from a local directory, measures supported kernels on the current GPU, compares
the candidates, and continues through teacher training and student distillation.
No account or cloud provider is required by the training code.

The released v1/v2 models retain their weights and revision history under the
alice-noa-chan organization. The new character image is used above.

## Releases

| Version | GitHub | Hugging Face | Status |
|---|---|---|---|
| 3 student non-IT | [`v3.0.2-students`](https://github.com/alice-noa-chan/haru/releases/tag/v3.0.2-students) | [`haru_3-student-base`](https://huggingface.co/alice-noa-chan/haru_3-student-base) | Current; default continuation model |
| 3 student IT | [`v3.0.2-students`](https://github.com/alice-noa-chan/haru/releases/tag/v3.0.2-students) | [`haru_3-student-chat`](https://huggingface.co/alice-noa-chan/haru_3-student-chat) | Current; experimental IT |
| 3 PairShare8-r48 non-IT | [`v3.0.2-students`](https://github.com/alice-noa-chan/haru/releases/tag/v3.0.2-students) | [`haru_3-student-pairshare-base`](https://huggingface.co/alice-noa-chan/haru_3-student-pairshare-base) | Unselected experimental candidate |
| 3 teacher non-IT | [`v3.0.2-students`](https://github.com/alice-noa-chan/haru/releases/tag/v3.0.2-students) | [`haru_3-teacher-base`](https://huggingface.co/alice-noa-chan/haru_3-teacher-base) | Current; larger teacher |
| 3 teacher IT | [`v3.0.2-students`](https://github.com/alice-noa-chan/haru/releases/tag/v3.0.2-students) | [`haru_3-teacher-chat`](https://huggingface.co/alice-noa-chan/haru_3-teacher-chat) | Current; larger experimental IT teacher |
| 2.0 | [`v2.0.0`](https://github.com/alice-noa-chan/haru/releases/tag/v2.0.0) | [`alice-noa-chan/haru_2`](https://huggingface.co/alice-noa-chan/haru_2) | Legacy |
| 1.1 | [`v1.1.0`](https://github.com/alice-noa-chan/haru/releases/tag/v1.1.0) | [`alice-noa-chan/haru_1.1`](https://huggingface.co/alice-noa-chan/haru_1.1) | Legacy |
| 1.0 | [`v1.0.0`](https://github.com/alice-noa-chan/haru/releases/tag/v1.0.0) | [`alice-noa-chan/haru`](https://huggingface.co/alice-noa-chan/haru) | Legacy |

## Legacy Haru v2.0 at a glance

| Setting | v2.0 | v1.1 |
|---|---:|---:|
| Vocabulary | 12,000 | 12,000 |
| Context length | 512 tokens | 512 tokens |
| Local chunk | 64 tokens | 64 tokens |
| Hidden size | 384 | 384 |
| Query / KV heads | 6 / 2 | 6 / 2 |
| Physical decoder cells | **6** | 3 |
| Recurrent depth | 6 | 6 |
| FFN size | 1,016 | 1,024 |
| Full-context binding block | enabled | enabled |
| Deep supervision weight | **0.0** | 0.15 |
| Trainable parameters | 16,983,213 | 11,634,459 |
| Training tokens | 4,259,840,000 | 753,664,000 |

v1.1 reused three physical cells twice:

```text
A -> B -> C -> A -> B -> C
```

v2.0 unfolds that into six independent cells, so no cell runs twice:

```text
A -> B -> C -> D -> E -> F
```

Unfolding is what the release-scale ablation pointed to: the arm without cell
sharing won by more than the paired spread. The cost, measured after the fact,
is that early exits no longer work; see [Recurrent depth](#recurrent-depth).

Training stopped at 4.26B of a planned 10.4B tokens. Two KoBEST measurements
1.5B tokens apart moved the mean by +0.003, inside the harness's own noise, so
the remaining budget was not buying anything measurable.

## What changed in v2.0

v2.0 uses a separate `haru-v2-unfolded` run and a retrained 12,000-token BPE
tokenizer. It does not overwrite the v1.1 or v1.0 artifacts.

| Setting | v2.0 | v1.1 |
|---|---:|---:|
| Physical decoder cells | 6 | 3 |
| FFN size | 1,016 | 1,024 |
| Deep supervision weight | 0.0 | 0.15 |
| Trainable parameters | 16,983,213 | 11,634,459 |
| Training tokens | 4,259,840,000 | 753,664,000 |
| Corpus | stories, encyclopaedic, textbook, web | mostly narrative |

Unfolding the recurrent stack into six independent cells follows the
release-scale ablation, where the arm without cell sharing beat CFRD by more
than the paired spread. The corpus grew from 0.75B to 2.6B tokens and was
n-gram decontaminated against all five KoBEST evaluation sets.

Two things regressed, and both are documented rather than smoothed over.
Early-exit inference no longer works, because it depended on cell reuse and
deep supervision and v2.0 dropped both; see
[Recurrent depth](#recurrent-depth). The auxiliary relation objective
memorised its training entities this run, reaching 100% strict-pair accuracy
on training permutations while held-out accuracy fell from 41% to 27%.

Training stopped at 4.26B of a planned 10.4B tokens. Two KoBEST measurements
1.5B tokens apart moved the mean by +0.003, inside the harness's own noise, so
the remaining budget was not buying measurable accuracy.

### What changed in v1.1

v1.1 added a third physical cell and a final full-context binding block, giving
all tokens one independent causal-attention pass after the recurrent stack, so
entity, role, and attribute evidence need not survive only through local chunks
and compressed summaries. It also introduced the 0.20-weight auxiliary relation
objective, which draws fresh entity permutations each step across location,
state, ownership, transfer, and speaker-attribution pairs.

## Install

Haru requires Python 3.11 or newer.

```bash
python -m pip install -r requirements.txt
```

## Load legacy v2 with Transformers

This section is for the preserved CFRD v2 model. Use the v3 example above for
the current student non-IT model, or [student IT usage](#student-it-usage) for IT.

The public inference format uses Safetensors and standard Transformers
AutoClasses. It does not load the training `.pt` checkpoint.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "alice-noa-chan/haru_2"
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
).eval()

inputs = tokenizer("작은 마을에 조용한 아침이 찾아왔어요.", return_tensors="pt")
output = model.generate(
    **inputs,
    max_new_tokens=120,
    do_sample=True,
    temperature=0.7,
    top_p=0.9,
    top_k=40,
    repetition_penalty=1.08,
    use_cache=False,
)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

`trust_remote_code=True` is required because CFRD is a custom Transformers
architecture. Review and pin a repository revision before using remote custom
code in a production environment.

## Generate from a local export

Set the prompt and sampling values in `config.py`, then run:

```bash
python generate.py
```

`generate.py` loads `AutoTokenizer` and `AutoModelForCausalLM`.
`INFERENCE_RECURSIONS` in `config.py` selects the depth. Leave it at 6 for
v2.0: depths 2 and 4 are untrained in this release and produce unusable
output. On v1.1 and v1.0 all three work.

## Architecture

Every recurrent step has three paths:

1. Local attention reads earlier tokens inside the same 64-token chunk.
2. Summary memory pools completed chunks into four compact slots and exposes
   only earlier chunks.
3. A SwiGLU feed-forward network transforms each token independently.

Summary memory has a learned per-head recency bias. Korean token embeddings
also receive a small projection of onset, vowel, coda, word-boundary, digit,
ASCII, punctuation, byte-fallback, and token-length features.

The v1.1 and v2.0 configurations then apply a non-recurrent full-context
causal attention and SwiGLU block before the shared language-model head. Older
configuration files do not enable this block, so existing exports remain
loadable with their original architecture.

v1.0 and v1.1 reuse their physical cells across the recurrent passes. v2.0
gives each pass its own cell, which is why its cost is parameters rather
than the early-exit flexibility the reuse provided.

See [RESEARCH.md](RESEARCH.md) for related work.

## Version comparison

All four models were evaluated with their native tokenizers. Cross-model
forced-choice accuracy uses the 37 cases for which both candidates have matched
token lengths in every tokenizer; adding v2.0's tokenizer reduced that shared
set from 42, so the v1.0 and v1.1 accuracies here differ from earlier releases
of this table because the case set changed, not the models. Bits per character
(BPC) normalizes the shared-text language-model score for tokenizer
differences; lower is better, and it is the one number here that compares
directly across all four.

| Model | Parameters | BPC | Factual choice | Counterfactual strict pairs |
|---|---:|---:|---:|---:|
| **Haru v2.0** | 16,983,213 | **2.562** | **20/37 (54.1%)** | **25/100** |
| Haru v1.1 | 11,634,459 | 2.631 | 16/37 (43.2%) | 21/100 |
| Haru v1.0 | 6,793,363 | 2.668 | 17/37 (45.9%) | 0/100 |
| Tiny-Ko-Stories-35M | 34,217,856 | 2.681 | 15/37 (40.5%) | 2/100 |

On narrative text Haru v2.0 leads all three metrics while using half the
parameters of Tiny-Ko-Stories-35M. BPC is the fair comparison: 2.562 against
2.681 on identical text.

The counterfactual column is this project's own task, and Haru is trained
against it while the reference model is not, so 25/100 versus 2/100 measures
the objective as much as the model. Read it as evidence that the relation
objective does something on held-out phrasings, not as a general capability
comparison.

Run `python compare_models.py` to reproduce the four-way comparison.

## Recurrent depth

The final held-out evaluation used 200 fixed batches at each depth.

| Depth | v2.0 loss | v2.0 PPL | v1.1 loss | v1.1 PPL |
|---:|---:|---:|---:|---:|
| 2 | 8.79562 | 6605.2 | 2.95689 | 19.238 |
| 4 | 5.56061 | 260.0 | 2.12258 | 8.353 |
| 6 | **3.38503** | **29.5** | 1.92052 | 6.825 |

**v2.0 is usable at depth 6 only.** Depths 2 and 4 collapse, and the cause is
a deliberate change rather than a defect. v1.1 reused three physical cells
twice, so an early exit ran the same trained cells fewer times and degraded
gracefully. v2.0 unfolds the stack into six independent cells and sets
`AUX_EXIT_LOSS_WEIGHT = 0.0`, so the depth-2 and depth-4 exits receive no
training signal at all. Early exit is a feature of cell reuse plus deep
supervision, and v2.0 dropped both.

Loss and perplexity are not comparable across the two releases: they use
different tokenizers, and v2.0 trains on a far broader corpus than v1.1's
mostly narrative data. A higher number here does not mean a worse model, which
is why the KoBEST table below is the comparison that counts.

## Korean benchmarks

Validation loss and the project's own counterfactual pairs cannot be compared
against any other model. `evaluate_korean.py` scores a Transformers export on
the five KoBEST tasks through lm-eval, the harness published baselines use.

```bash
python evaluate_korean.py runs/<RUN_NAME>/transformers
```

The tasks mix two-way and four-way formats, so the mean has no fixed floor and
is printed beside the mean of the chance levels. Read the "vs chance" column,
not the mean: 0.450 is what a coin flip scores.

| Task | v2.0 | v1.1 | Chance | v2.0 vs chance |
|---|---:|---:|---:|---:|
| kobest_boolq | 0.507 | 0.502 | 0.50 | +0.007 |
| kobest_copa | 0.529 | 0.500 | 0.50 | +0.029 |
| kobest_hellaswag | **0.314** | 0.224 | 0.25 | **+0.064** |
| kobest_sentineg | 0.509 | 0.496 | 0.50 | +0.009 |
| kobest_wic | 0.488 | 0.488 | 0.50 | -0.012 |
| **mean** | **0.469** | 0.442 | 0.450 | **+0.019** |

v1.1 sat at or below chance on every task. v2.0 is above chance on four of
five, and hellaswag at 0.314 against a 0.25 chance level is the first evidence
in this project of a task being learned rather than guessed. wic is unchanged
at 0.488, below chance, in both releases.

### Against other sub-20M Korean models

Every row was scored locally with the same harness, task list and settings, so
the numbers are comparable to each other rather than quoted from model cards.

| Model | Parameters | Mean | Chance | vs chance |
|---|---:|---:|---:|---:|
| **Haru v2.0** | **17.0M** | **0.469** | 0.450 | **+0.019** |
| minpeter/tiny-ko-20m-sft | 20.0M | 0.463 | 0.450 | +0.013 |
| minpeter/tiny-ko-20m-base | 20.0M | 0.457 | 0.450 | +0.007 |
| Haru v1.1 | 11.6M | 0.442 | 0.450 | -0.008 |

Per task:

| Task | Haru v2.0 | tiny-ko-20m-sft | tiny-ko-20m-base | Chance |
|---|---:|---:|---:|---:|
| kobest_boolq | **0.507** | 0.501 | 0.504 | 0.50 |
| kobest_copa | **0.529** | 0.502 | 0.508 | 0.50 |
| kobest_hellaswag | 0.314 | **0.330** | 0.288 | 0.25 |
| kobest_sentineg | **0.509** | 0.491 | 0.496 | 0.50 |
| kobest_wic | 0.488 | 0.488 | 0.488 | 0.50 |

Haru v2.0 leads on the mean with 15% fewer parameters, and leads on three of
the five tasks. tiny-ko-20m-sft is ahead on hellaswag, the one task where all
three models are clearly above chance.

These are small margins on a benchmark where chance is 0.450, and no model here
is close to useful on wic, which all three score below chance. The honest
summary is that sub-20M Korean models are all near the floor, and Haru v2.0 is
slightly further from it than the others tested.

This is a data result, not an architecture one. v1.1 saw 0.75B tokens of
children's stories; a Pythia-scale baseline sees roughly 400x more text across
far more domains, and KoBEST asks for world knowledge, sentiment, and word
sense that children's stories barely contain.

The English suite these models are usually reported on is unavailable to Haru
at any effort: its tokenizer spends 1.02 tokens per English character against
0.29 per Korean character, and 292 of its 12,000 pieces are ASCII with 256 of
those byte fallbacks. An English score would measure the tokenizer.

Evaluation needs its own environment, since lm-eval requires transformers 4.x
while the project targets 5.x:

```bash
uv venv .venv-eval --python 3.11
uv pip install --python .venv-eval/Scripts/python.exe lm-eval==0.4.9 transformers==4.57.1 torch sentencepiece "datasets<4"
```

## Architecture comparison

CFRD reuses three physical cells across six recurrences, so it does not spend
compute the way its parameter count suggests. Measured with
`torch.utils.flop_counter` on a 512-token forward:

| Model | Parameters | GFLOPs | Blocks applied |
|---|---:|---:|---:|
| Haru v1.1 CFRD (depth 6) | 11,634,459 | 17.31 | 7 |
| Dense 4 layers x FFN 1184 | 11,669,377 | 11.95 | 4 |
| Dense 7 layers x FFN 1184 | 16,943,233 | 17.34 | 7 |

Holding parameters fixed leaves CFRD with about 1.45x the forward FLOPs, so a
lone "same parameter count" comparison is not a fair test. `compare_architectures.py`
therefore trains two controls on identical windows in an identical order:

- **parameter-matched** (+0.30% parameters, -30.98% FLOPs). CFRD must win this
  for recurrent folding to be worth anything.
- **compute-matched** (+45.63% parameters, +0.21% FLOPs). Only this arm can
  support a claim about quality per parameter.

```bash
python compare_architectures.py --scale small              # CPU direction check
python compare_architectures.py --scale small --ablate     # plus within-CFRD arms
python compare_architectures.py --scale release            # GPU, config.py architecture
```

The release scale needs a GPU and the packed corpus; the same two commands run
anywhere one is available:

```bash
python compare_architectures.py --scale release
python compare_architectures.py --scale release --ablate
```

Baseline shapes are derived from the CFRD configuration rather than hard-coded,
so they stay matched when the architecture changes. To train a single dense arm
through the normal pipeline instead, set `MODEL_ARCH = "dense-baseline"` and a
new `RUN_NAME` in `config.py`.

### Result at release scale

Three seeds, 6,000 steps, 49,152,000 tokens per arm per seed, at the release
architecture, with the relation objective at weight 0.20 in every arm. Every
arm in a table ran on one GPU of the same type, so the comparison does not
depend on which type that was. A positive delta means CFRD won. "Beyond spread" marks deltas larger than
the spread of the paired per-seed differences; the others are noise.

| Arm | Parameters | GFLOPs | Validation loss | vs CFRD | Beyond spread | Strict pairs |
|---|---:|---:|---:|---:|:---:|---:|
| CFRD without cell sharing | 17,047,725 | 17.31 | **3.3212** | -0.0586 | yes | 0.370 |
| CFRD with full-context cells | 10,944,393 | 16.03 | 3.3565 | -0.0233 | yes | 0.253 |
| CFRD without deep supervision | 11,634,459 | 17.31 | 3.3744 | -0.0054 | yes | **0.377** |
| CFRD | 11,634,459 | 17.31 | 3.3798 | reference | | 0.263 |
| Dense, parameter-matched, deep-supervised | 11,669,377 | 11.95 | 3.3842 | +0.0044 | no | 0.313 |
| Dense, compute-matched | 16,943,233 | 17.34 | 3.3846 | +0.0048 | no | 0.300 |
| Dense, parameter-matched | 11,669,377 | 11.95 | 3.4294 | +0.0496 | yes | 0.263 |
| CFRD without binding block | 10,060,057 | 15.70 | 3.4664 | +0.0866 | yes | 0.267 |

**CFRD beats a plain dense decoder, but not because of the folding.** CFRD
trains with auxiliary exits at depths 2 and 4 that a plain dense baseline does
not have. Giving the dense arm the same auxiliary exits costs no parameters,
because the head is tied to the embedding, and closes 91% of the gap. What
remains, 0.0044, is inside the noise.

**The largest effect in the table is removing parameter sharing.** Giving each
recurrence its own cell wins by 0.0586 on every seed, and also scores best on
entity binding. The fold is the one component that does not pay for itself.
The rest do: removing the binding block is the worst result measured, and at a
matched budget the unfolded model still beats the compute-matched dense arm by
0.0634.

Strict pair accuracy has a chance level of 0.25 and is too noisy at this budget
to rank arms: CFRD's own three seeds ran 0.10, 0.23, and 0.46. Only the
unfolded and no-deep-supervision arms clear chance on every seed. See
[RESEARCH.md](RESEARCH.md) for per-seed figures and what the table rules out.

### Result at compact scale

At 3.3M parameters and a far shorter budget the same table comes out the other
way, which is why the release-scale run above was needed.

A CPU-scale replication: six arms, three seeds, 300 steps,
614,400 tokens per arm per seed, at 3.3M parameters rather than 11.6M. Every
paired delta exceeded its own spread across seeds.

| Arm | Parameters | GFLOPs | Validation loss | vs CFRD | Strict pairs |
|---|---:|---:|---:|---:|---:|
| CFRD | 3,339,673 | 1.93 | 4.7273 | reference | 0.110 |
| Dense, parameter-matched | 3,364,801 | 1.72 | **4.6557** | -0.0715 | 0.203 |
| Dense, compute-matched | 3,809,089 | 1.95 | **4.6518** | -0.0754 | **0.343** |
| CFRD without binding block | 2,945,687 | 1.73 | 4.7920 | +0.0647 | 0.043 |
| CFRD without cell sharing | 3,791,327 | 1.93 | 4.6958 | -0.0315 | 0.043 |
| CFRD with full-context cells | 3,166,665 | 1.82 | 4.7911 | +0.0638 | 0.050 |

No CFRD configuration reached a plain dense decoder on either metric, at
matched parameters or at matched compute. Strict pair accuracy has a chance
level of 0.25, since both directions of a pair must flip.

Both tables are accurate where they were measured. The release-scale run has
roughly 80x the tokens per arm and 3.5x the parameters, and that difference is
what separates the two outcomes, so the compact-scale result should be read as
a lower bound on where folding starts to pay rather than as a verdict on the
architecture. See [RESEARCH.md](RESEARCH.md) for per-seed figures.

## Train from source

### 1. Add text

Place `.txt` or `.jsonl` files under `data/`. TXT uses one sample per line.
JSONL uses the `text` field. Source files under `data/` are excluded from Git.

### 2. Train the tokenizer

```bash
python tokenizer_train.py
```

### 3. Pack train and validation streams

```bash
python prepare_data.py
```

Text is normalized to Unicode NFC. A stable BLAKE2 hash assigns each record to
one split. BOS and EOS tokens separate records in the packed stream.

### 4. Run tests

```bash
python smoke_test.py
```

The suite checks shapes, gradients, causality, partial chunks, exact checkpoint
resume (including the dynamic relation sampler), counterfactual-pair leakage
and gradients, Safetensors parity, AutoClass loading, tokenizer round trips,
progress and ETA reporting across a resume, and that the configured model stays
inside the 17M parameter ceiling.

### 5. Train and evaluate

```bash
python train_legacy.py
python evaluate.py
```

Review model, optimizer, schedule, and path settings in `config.py` first. Use
a new `RUN_NAME` when changing an architecture or training schedule. The
current defaults isolate the tokenizer, packed data, checkpoints, and logs
under `haru-v2-unfolded` paths.

### 6. Export

```bash
python export_transformers.py
```

The exporter writes the tokenizer, custom Transformers code, configuration,
model card, generation configuration, and `model.safetensors` under
`runs/<RUN_NAME>/transformers/`. It then reloads the directory through
AutoClasses and verifies all serialized tensors and output logits.

## Project files

| File | Purpose |
|---|---|
| `config.py` | Paths, architecture, training, and generation settings |
| `model.py` | CFRD core model |
| `configuration_cfrd.py` | Transformers configuration |
| `modeling_cfrd.py` | Transformers causal-LM implementation |
| `tokenization_cfrd.py` | Transformers tokenizer implementation |
| `tokenizer_train.py` | SentencePiece tokenizer training |
| `prepare_data.py` | Packed token-stream creation |
| `train_legacy.py` | CFRD training, validation, checkpoints, and exact resume |
| `train.py` | Dense story-model comparison, teacher training, and distillation |
| `haru/` | Portable dense-model data, training, evaluation, and export modules |
| `evaluate.py` | Recurrent-depth evaluation |
| `evaluate_korean.py` | KoBEST zero-shot scoring through lm-eval |
| `export_transformers.py` | Safetensors and AutoClass export |
| `baseline_model.py` | Dense Transformer control for CFRD ablations |
| `model_factory.py` | Architecture selection for training and evaluation |
| `compare_architectures.py` | CFRD versus matched dense baselines |
| `compare_models.py` | Reproducible v1.0/v1.1/v2.0/35M comparison |
| `select_checkpoint.py` | Reports which checkpoint the training log favours |
| `generate.py` | Transformers-based local generation |
| `download_data.py` | Corpus download, refusing benchmark datasets |
| `decontaminate.py` | Benchmark n-gram removal from a corpus |
| `smoke_test.py` | Fast correctness tests |
| `RESEARCH.md` | Related architecture research |

## Known limitations

- Fixed chunk boundaries do not follow sentences or story boundaries.
- Summary memory can lose names, quotations, and exact event details.
- Generation has no KV or recurrent-state cache yet.
- Longer continuations may repeat ideas or drift between entities.
- v2.0 runs at recurrent depth 6 only. Depths 2 and 4 are untrained and
  collapse; v1.1 and v1.0 support all three.
- Generation repeats itself within a sentence or two, entity reference is
  unreliable, and encyclopaedic prompts reproduce surface form, including
  wiki markup, without the underlying facts.
- v2.0's auxiliary relation objective memorised its training entities:
  100% strict pairs on training permutations against held-out accuracy
  falling from 41% to 27%. It also distorted checkpoint selection, since the
  weighted relation term varied 30x more than the language-model term it was
  added to. Use `select_checkpoint.py` before trusting `best.pt`.
- Speaker attribution and transfer bindings remain weak.
- No released Haru checkpoint has itself been compared against a matched dense
  Transformer. The release-scale comparison trains fresh arms at 49.2M tokens
  each, so it does not retroactively validate the v1.0 or v1.1 artifacts.
- CFRD's advantage over a parameter-matched dense decoder is explained by its
  auxiliary exits, not by the fold. With supervision equalized the two are
  indistinguishable, and removing parameter sharing is the largest measured
  gain in the table.
- The shared 4e-4 learning rate is CFRD's own tuned value and remains the last
  uncontrolled variable large enough to affect the ranking.

## Training data notice

The training corpus is not distributed with the code or model weights.

## License

Haru source code and model weights are released under the
[MIT License](LICENSE).

## Completed experimental students

Selected student: **gated8-13m**, 13,688,705 parameters. Both candidates completed the same 500M-token budget.

- [student-base](https://huggingface.co/alice-noa-chan/haru_3-student-base): FP32 weights, MIT license and usage examples.
- [teacher-chat](https://huggingface.co/alice-noa-chan/haru_3-teacher-chat): FP32 weights, MIT license and usage examples.
- [student-chat](https://huggingface.co/alice-noa-chan/haru_3-student-chat): FP32 weights, MIT license and usage examples.
- [PairShare8-r48 non-IT](https://huggingface.co/alice-noa-chan/haru_3-student-pairshare-base): the unselected experimental candidate, published independently with the same FP32 weights as its original branch.

[Test evaluation](results/student_final_evaluation.json) includes BPC, relation tests, fixed continuations and CPU timings. One training seed; no claim of being strongest under 18M.

### Two candidates and the selection decision

Both students have **13,688,705 parameters** and completed **500,039,680**
distillation tokens using the same frozen teacher. PairShare8-r48 shares each
SwiGLU FFN across two adjacent layers and adds a rank-48 linear residual adapter
per layer. Attention layers and KV caches remain independent. Gated8 uses
independent FFNs with width 512; PairShare uses width 960.

| Candidate | Validation story BPC ↓ | Training-host CPU generation (4 threads) | Decision |
|---|---:|---:|---|
| PairShare8-r48 | 0.945834 | 93.28 tokens/s | Preserved as an experimental non-IT model |
| Gated8-13m | 0.949001 | 110.63 tokens/s | Selected default; also distilled into IT |

The paired document-bootstrap 95% interval for PairShare minus Gated validation
BPC was **[-0.009002, 0.003038]**, including zero. Under the predeclared rule,
the statistically indistinguishable validation result made CPU generation speed
the deciding factor. Test scores did not drive selection. Only one training
seed was used; the bootstrap does not measure variation between training seeds.

PairShare is available in its [independent repository](https://huggingface.co/alice-noa-chan/haru_3-student-pairshare-base)
and the original [`pairshare8-r48` branch](https://huggingface.co/alice-noa-chan/haru_3-student-base/tree/pairshare8-r48).
These contain the same trained weights. **No PairShare IT checkpoint was trained.**
To use the experimental non-IT candidate, change the repository in the plain
continuation example to `alice-noa-chan/haru_3-student-pairshare-base`; no branch
argument is needed. Both candidates are included in the
[Haru collection](https://huggingface.co/collections/alice-noa-chan/haru-6abb683d0a8b9677162d7704).

English model-card sources for the [teacher base](model_cards/teacher-base.md),
[teacher IT](model_cards/teacher-chat.md), and
[experimental student](model_cards/student-pairshare-base.md) are maintained here.

### Student IT usage

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "alice-noa-chan/haru_3-student-chat"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(repo, trust_remote_code=True).eval()
inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": "토끼가 친구를 만나는 동화를 이어 써 주세요."}],
    add_generation_prompt=True,
    return_tensors="pt",
    return_dict=True,
)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=120, do_sample=True, temperature=0.8, top_p=0.9, use_cache=True)
print(tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True))
```

Input and generated output together must fit 1,024 tokens. For non-IT continuation, use
`alice-noa-chan/haru_3-student-base` and plain text rather than a chat template.

The chat template includes the BOS token used by the training sampler. Role tokens
remain special tokens under Transformers 4.57.1 and 5.17.0, so
`skip_special_tokens=True` removes the assistant turn boundary. Regression checks
compare the complete multi-turn chat token IDs to the actual training sampler,
including newlines. Use the latest model revision for the corrected tokenizer.

### Measured results and remaining weaknesses

All models below used the same 64 held-out raw test stories at context 512.
Lower BPC is better. IT BPC here scores plain continuation, separately from
chat-formatted instructions; it is not an instruction-following score.

| Model | Parameters | Raw story test BPC |
| --- | ---: | ---: |
| Earlier v2 | 16,983,213 | 1.1467 |
| Teacher non-IT | 30,997,377 | 0.8718 |
| PairShare8-r48 non-IT | 13,688,705 | 0.9529 |
| Gated8 non-IT, selected | 13,688,705 | 0.9606 |
| Teacher IT | 30,997,377 | 0.9490 |
| Selected student IT | 13,688,705 | 1.0349 |

The earlier-v2 result is recorded in the [teacher comparison](results/teacher_base_evaluation.json).
The shared student has slightly lower test BPC, while the predeclared
validation-plus-CPU rule selected the independent control. Test results did not
change model selection. Parameter counts, tokenizers and training mixes differ
from v2, so this does not isolate the new architecture's effect.

On the small strict program task suite, student IT scored 53/70 exact matches
with familiar entities and templates, 7/70 with novel entities, and 0/70 when
templates changed. Teacher IT scored 53/70, 9/70 and 0/70 respectively. These
results indicate weak generalization rather than reliable reasoning.

Actual chat-formatted greedy stories still lose important objects, promises and
event continuity; student IT also repeats starlight dialogue. IT does not improve
plain-story BPC in this run. The non-IT student is the default for plain
continuation; the IT checkpoint is an experimental comparison, not a general
assistant. Both student candidates remain available for research.

[Compatibility verification and saved IT examples](results/hf_compatibility_verification.json)
record independent loading of the current public revisions in Transformers 5.17.0,
exact FP32 equality to recovered checkpoints, cache/plain generation agreement,
and remote tokenizer parity with training under Transformers 4.57.1 and 5.17.0.
