"""Save and check standalone local Transformers files for a dense Haru v4 model."""

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, PreTrainedTokenizerFast

from configuration_haru_v4 import HaruV4Config
from haru.runtime import atomic_json
from modeling_haru_v4 import HaruV4ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = (
    "달빛이 비치는 숲속에 작은 토끼가 살았어요.",
    "지우와 하늘이는 비가 그친 뒤에 무지개를 보았어요. 그때",
    "오늘은 12월 25일이에요. ABC!",
    "바닷가의 조약돌은",
)


def write_files(model, tokenizer_file, output):
    c = model.cfg
    if c.mode != "dense" or c.full_rope or not c.head_gate or c.value_residual or c.smear or c.taper:
        raise ValueError("Use the dense Haru v4 story architecture")
    cfg = HaruV4Config(
        vocab_size=c.vocab,
        hidden_size=c.width,
        intermediate_size=c.ffn,
        num_hidden_layers=c.layers,
        num_attention_heads=c.heads,
        num_key_value_heads=c.kv_heads,
        max_position_embeddings=c.context,
        final_channel_gate=model.blocks[-1].gate_update is not None,
    )
    with torch.device("meta"):
        wrapper = HaruV4ForCausalLM(cfg)
    wrapper.load_state_dict(model.state_dict(), strict=True, assign=True)
    wrapper.eval()
    wrapper.generation_config = GenerationConfig(eos_token_id=1, pad_token_id=0, suppress_tokens=[0], use_cache=True)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_file),
        pad_token="<pad>",
        eos_token="<eos>",
        padding_side="left",
        model_max_length=c.context,
        model_input_names=["input_ids", "attention_mask"],
    )
    if len(tokenizer) != c.vocab or tokenizer.pad_token_id != 0 or tokenizer.eos_token_id != 1:
        raise ValueError("Wrong tokenizer dimensions or special tokens")
    wrapper.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    # Preserve the exact tokenizer bytes that the training manifest binds.
    shutil.copyfile(tokenizer_file, output / "tokenizer.json")
    for name in ("modeling_haru_v4.py", "configuration_haru_v4.py"):
        shutil.copyfile(ROOT / name, output / name)
    shutil.copyfile(ROOT / "LICENSE", output / "LICENSE-CODE")
    settings = json.loads((output / "tokenizer_config.json").read_bytes())
    settings.update(
        tokenizer_class="PreTrainedTokenizerFast",
        model_input_names=["input_ids", "attention_mask"],
        padding_side="left",
        model_max_length=c.context,
    )
    atomic_json(output / "tokenizer_config.json", settings)


@torch.inference_mode()
def greedy(model, prefix, steps):
    ids = prefix.clone()
    for _ in range(steps):
        logits = model(ids, positions=(slice(None), -1))
        token = logits[:, 1:].argmax(-1, keepdim=True) + 1
        ids = torch.cat((ids, token), dim=1)
        if token.item() == 1:
            break
    return ids


@torch.inference_mode()
def verify_files(model, tokenizer_file, output):
    model.eval()
    original = Tokenizer.from_file(str(tokenizer_file))
    weights = load_file(output / "model.safetensors")
    native = model.state_dict()
    if set(weights) != set(native):
        raise ValueError("Unexpected model keys")
    for name, tensor in native.items():
        if (
            tensor.dtype != torch.float32
            or weights[name].dtype != tensor.dtype
            or not torch.equal(tensor, weights[name])
        ):
            raise ValueError(f"Changed tensor {name}")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid tensor {name}")
    del weights
    loaded = AutoModelForCausalLM.from_pretrained(output, trust_remote_code=True, local_files_only=True).eval()
    tok = AutoTokenizer.from_pretrained(output, config=loaded.config, local_files_only=True, trust_remote_code=False)
    if (
        loaded.config.vocab_size != len(tok)
        or tok.eos_token_id != 1
        or tok.pad_token_id != 0
        or tok.padding_side != "left"
    ):
        raise ValueError("Reloaded token conventions differ")
    maximum = 0.0
    for prompt in PROMPTS:
        batch = tok(prompt, return_tensors="pt")
        ids = batch.input_ids
        if ids[0].tolist() != original.encode(prompt).ids or tok.decode(ids[0]) != prompt:
            raise ValueError("Tokenization or decoding changed")
        expected = model(ids)
        logits = loaded(**batch, use_cache=False).logits
        torch.testing.assert_close(expected, logits, atol=1e-4, rtol=1e-5)
        maximum = max(maximum, float((expected - logits).abs().max()))
        reference = greedy(model, ids, 12)
        for cache in (True, False):
            gen = loaded.generate(**batch, do_sample=False, max_new_tokens=12, use_cache=cache)
            if not torch.equal(gen, reference):
                raise ValueError("Generated tokens differ after export")
    padded = tok(list(PROMPTS), padding=True, return_tensors="pt")
    result = loaded(**padded, use_cache=False).logits
    for i, mask in enumerate(padded.attention_mask.bool()):
        unpadded = model(padded.input_ids[i, mask][None])
        torch.testing.assert_close(result[i, mask], unpadded[0], atol=2e-4, rtol=2e-5)
    return dict(
        tensors=len(native),
        prompts=len(PROMPTS),
        max_logit_error=maximum,
        greedy_tokens_checked=12,
        cached=True,
        uncached=True,
        left_padding=True,
    )
