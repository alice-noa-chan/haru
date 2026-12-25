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
