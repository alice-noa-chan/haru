# Haru v4 releases and local exports

The [Haru collection](https://huggingface.co/collections/alice-noa-chan/haru-6abb683d0a8b9677162d7704)
includes the standard model, the three-epoch Large model, the experimental
student and the [optional reviewers](https://huggingface.co/alice-noa-chan/haru_4_reasoning).
See [the quick start](../README.md#try-haru-v4) for online and offline use.
The published `haru_4_large` corresponds to the local `haru_4_large_epoch3`
export. The original one-epoch teacher remains a local training artifact.

The GitHub CLI verifies each file against [the v4 checksums](../haru/v4_checksums.json).
The review files contain only the learned phases and Hunsu tensors. Each
stores the SHA-256 of the matching exported base in Safetensors metadata.
The dense Transformers path does not need the review files.

## Build locally

Haru v4 and haru_large use independent vocabularies and weights. The
Transformers implementation preserves the shared input and output table,
partial rotary positions, query and key normalization, grouped queries,
head gates and SwiGLU. All projections use their native tensor names.
Only the dense decoder is included. The optional reviewer has separate
weights and is outside these runs.

The three-epoch Large candidate has two extra projection matrices in
its final attention block. The saved configuration enables this path
with `final_channel_gate`. Original exports use the default disabled
setting. The offline round trip checks every tensor and compares greedy
outputs with and without caching.

The custom model supports a dynamic key and value cache and left-padded
generation. Attention masks cover the full sequence including any cache.
The training loss shifts labels by one and ignores -100. Test the wrapper
with `python -m unittest tests.test_haru_v4_hf`. Tests compare native logits,
incremental decoding, padding, labels and an offline AutoModel reload.
The model folders need their own Python files. Review them before setting
`trust_remote_code=True`. Load the model first and pass `config=model.config`
to AutoTokenizer. This lets Transformers reuse the custom configuration
without trying to infer a built-in model type. The export process has no
upload step.

After each run, use `python -m checks.release_validation haru` or
`python -m checks.release_validation haru_large` with the original
screened pack and best.pt. The check verifies the run identity, tensor
shapes, order hash, parameter count and tokenizer. Reproduce the loss
on the first 1,024 validation stories before scoring the other 9,078.
The latter stories were held out from checkpoint selection in this run.
Both scores use real prediction targets including EOS, with padding
ignored. The two vocabularies differ, so their per-token losses cannot
be compared directly. These are internal validation results.

Run `python -m checks.story_bytes` after both runs to compare the
selected checkpoints. The command verifies that all 9,078 reserved
stories have identical bytes in the same order. Each model reads the
text before the first space. Score the first space and the remaining
text, excluding EOS and padding. Divide the total negative log probability
in bits by the number of UTF-8 bytes scored. A lower number means the
model assigned more probability to those continuations. This measure
does not test factual accuracy or creative writing.

`haru.story_hub` keeps the original tokenizer bytes and saves one
float32 safetensors file. The verifier checks every tensor, token IDs,
full logits, left-padded batches and cached and uncached greedy generation.
Test the round trip with `python -m unittest tests.test_story_hub`. The
included MIT LICENSE covers the implementation and model weights.
The original dataset retains its CC BY 4.0 license.

Run `python -m haru.export_story haru --dataset OWNER/NAME` with
the actual dataset credit from the local data record. Repeat for
`haru_large`. Add `--comparison runs/story-bytes.json` to include the
matched continuation score. The exporter checks the checkpoint hash
and story count before writing it. The command reads the training outputs and
validation reports and creates runs/huggingface/haru_4 and haru_4_large.
The JSON checksum records stay beside the folders. Do not include
training logs, optimizer states, credentials or raw stories in either
model directory. A new export refuses to overwrite an existing folder.

Use `python -m haru.export_story haru_large_epoch3 --dataset OWNER/NAME`
to write the selected continuation under `runs/huggingface/haru_4_large_epoch3`.
Keep the original Large report and weights available. The exporter verifies
the parent, replays both shuffles and counts targets only up to the selected
step. It reads the training file sequentially and indexes the per-row
counts in shuffle order to avoid random disk reads. The model card
distinguishes additional targets from the cumulative
count. If the parent retained the lowest validation loss, keep its existing
export. The final training checkpoint remains in the experiment folder.
