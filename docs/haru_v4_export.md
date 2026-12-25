# Local Hugging Face files for the Korean story models

Haru v4 and haru_large use independent vocabularies and weights. The
Transformers implementation preserves the shared input and output table,
partial rotary positions, query and key normalization, grouped queries,
head gates and SwiGLU. All projections use their native tensor names.
Only the dense decoder is included. The optional reviewer has separate
weights and is outside these runs.

The custom model supports a dynamic key and value cache and left-padded
generation. Attention masks cover the full sequence including any cache.
The training loss shifts labels by one and ignores -100. Test the wrapper
with `python -m unittest test_haru_v4_hf`. Tests compare native logits,
incremental decoding, padding, labels and an offline AutoModel reload.
The model folders need their own Python files. Review them before setting
`trust_remote_code=True`. The export process has no upload step.
