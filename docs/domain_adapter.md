# A small mixed-domain output layer for Haru Large

Large learned its original distribution from stories. This experiment freezes the
whole decoder and adds a residual layer between its last RMS normalization and
the tied vocabulary projection. The layer projects 768 channels to 32, applies
SiLU, then projects back to 768. The second projection starts at zero. A new
adapter therefore starts with exactly the base logits.

The optional gate has 16 hidden units. It predicts whether the current hidden
state comes from general text or a story. Each position sees only its own
causal decoder state. At inference, the sigmoid output scales the correction.
The gate gets no document labels and does not need future tokens at inference.
It adds 12,321 weights to the 49,952 in the residual layer.

## Results on the shared test passages

Leave the original readout enabled for story writing. The gated correction
helped on all 128 textbook passages but made story prediction worse on average.
The [paired results](../results/haru_large_domain_shared.json) use the same
passages and the same unit as the [v3 comparison](haru_family.md).

| Test | v3 Teacher | Original Large | Large with gate |
| --- | ---: | ---: | ---: |
| Story bits per character | 0.9640 | 0.8922 | 0.9088 |
| Textbook bits per character | 1.2817 | 5.7462 | 5.0509 |
| Correct fact pairs | 2/48 | 2/48 | 2/48 |

Compared with the original Large model, the correction reduced textbook loss
by 12.1% and increased story loss by 1.9%. The paired 95% intervals for the
change in bits per character were −0.733 to −0.660 on textbooks and +0.012 to
+0.021 on stories. It improved 188 of 512 story passages. The earlier v3 Teacher
still predicts textbook prose much better. These scores measure next-token
prediction and paired choices. They give no evidence of improved conversation.

## Validation on short windows

Each cell is the mean bits per token on the same 24 windows. Lower is better.
The [plain adapter](../results/haru_large_domain_validation.json) helped every sampled general text window but increased
story loss by 4.6%. The gate reduced that increase to 0.17%.

| Domain | Base Large | Plain correction | Gated correction |
| --- | ---: | ---: | ---: |
| Story | 3.551 | 3.715 | 3.557 |
| Textbooks | 8.641 | 7.363 | 7.362 |
| Wiki | 9.766 | 8.384 | 8.385 |
| Web | 9.598 | 8.806 | 8.810 |

## Train locally

Use the screened Large tokenizer and the existing local Korean corpus.
Keep each output directory separate.

```powershell
python -m haru.domain_adapter --output runs/domain-adapter/large
python -m haru.domain_adapter --gated --output runs/domain-adapter/large-gated
```

Seed 351 selects windows from the first 2,048 records in each split of the
story, textbook, wiki and web files. Each training sample has 64 prediction
targets. The sampler checks split labels, draws one window per document,
and rejects exact document and token window duplicates across the sampled
training and validation sets. It does not check near duplicates or establish
that the base decoder has never seen validation text.

A separate check compared the 8,704 distinct contiguous sequences of 32 tokens
in the 256 adapter training windows against the tokenized test passages.
None matched. The check covers only the sampled adapter data.

Each domain contributes 64 training windows and 24 validation windows.
The residual layer trains for two epochs on 16,384 distinct target positions.
The gate learns separately for four epochs on these same states, with balanced
class weights. Both use AdamW with a learning rate of 0.004 and 256 positions
per update. Validation reports bits per token. These small samples inform
development and cannot establish gains on unseen tasks.

## Load and compare

```powershell
python -m haru.inference --profile haru_large --base runs/haru_large-main/best.pt --tokenizer runs/haru-screened/tokenizer.json --domain-adapter runs/domain-adapter/large-gated/adapter.pt --prompt "비가 내리는 이유는"
```

The inference command verifies the original checkpoint and tokenizer binding.
It installs the adapter once for both cached and full decoding. Omit
`--domain-adapter` for unchanged Large logits. The optional span reader can
be used separately or with the output layer. The experimental review head
uses its original projection and remains a separate configuration.

For short extractive answers, add the [trained span reader](span_memory.md).
These two additions bring Large to 98,814,754 parameters. An example with
both enabled returned the noun for the borrowed item and stopped.

```powershell
python -m haru.inference --profile haru_large --base runs/haru_large-main/best.pt --tokenizer runs/haru-screened/tokenizer.json --domain-adapter runs/domain-adapter/large-gated/adapter.pt --span-memory runs/span-memory/large-v2.pt --short-answer --prompt "가을은 소설책을 빌렸어요. 가을은 운동화를 샀어요. 가을이 빌린 물건은"
```

## Compare on the earlier test set

For a paired evaluation, first keep the original `haru_large.json` from
the [family comparison](haru_family.md) in `runs/family-comparison`.

```powershell
python -m checks.domain_comparison --adapter runs/domain-adapter/large-gated/adapter.pt --output runs/domain-adapter/shared
```

This check verifies the base and tokenizer hashes and the ordered test texts.
It uses the same 512 story passages, 128 textbook passages and 48 fact pairs
as the family comparison. Lower bits per character means better prediction.
The interval resamples matched documents 4,000 times. The span reader does
not participate in this test.
