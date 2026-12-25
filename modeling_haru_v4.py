"""Transformers inference for the dense, gated Korean Haru v4 decoder."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

try:
    from .configuration_haru_v4 import HaruV4Config
except ImportError:
    from configuration_haru_v4 import HaruV4Config


def rotate(x, cos, sin):
    a, b, rest = x.split([x.size(-1) // 4, x.size(-1) // 4, x.size(-1) // 2], dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, rest), dim=-1)


class FinalChannelGate(nn.Module):
    """Keep the same low-rank projections as the native training checkpoint."""

    def __init__(self, c):
        super().__init__()
        rank = c.num_attention_heads // 2
        self.project = nn.Sequential(
            nn.Linear(c.hidden_size, rank, bias=False), nn.Linear(rank, c.hidden_size, bias=False)
        )

    def forward(self, normalized, logits):
        return logits.unsqueeze(-1) + self.project(normalized).unflatten(-1, (logits.size(-1), -1))


class HaruLayer(nn.Module):
    def __init__(self, c, *, final=False):
        super().__init__()
        self.dim = c.head_dim
        self.kv = self.dim * c.num_key_value_heads
        self.pre = nn.RMSNorm(c.hidden_size, eps=1e-6)
        self.qkv_gate = nn.Linear(c.hidden_size, c.hidden_size + 2 * self.kv + c.num_attention_heads, bias=False)
        self.gate_update = FinalChannelGate(c) if final and c.final_channel_gate else None
        self.q_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.k_norm = nn.RMSNorm(self.dim, eps=1e-6)
        self.out = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.post = nn.RMSNorm(c.hidden_size, eps=1e-6)
        self.gate_up = nn.Linear(c.hidden_size, 2 * c.intermediate_size, bias=False)
        self.down = nn.Linear(c.intermediate_size, c.hidden_size, bias=False)

    def forward(self, x, rope, mask, cache, index):
        batch, length, width = x.shape
        normalized = self.pre(x)
        q, k, v, g = self.qkv_gate(normalized).split((width, self.kv, self.kv, width // self.dim), dim=-1)

        def heads(t):
            return t.view(batch, length, -1, self.dim).transpose(1, 2)

        cos, sin = (t.to(q.dtype) for t in rope)
        q = rotate(self.q_norm(heads(q)).to(q.dtype), cos, sin)
        k = rotate(self.k_norm(heads(k)).to(k.dtype), cos, sin)
        # Gate columns leave some value rows misaligned for CUDA Flash Attention.
        v = heads(v).contiguous()
        if cache is not None:
            k, v = cache.update(k, v, index)
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8:
            groups = q.size(1) // k.size(1)
            k, v = k.repeat_interleave(groups, 1), v.repeat_interleave(groups, 1)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=q.size(1) != k.size(1)
        )
        logits = g.unsqueeze(-1) if self.gate_update is None else self.gate_update(normalized, g)
        y = y.transpose(1, 2) * logits.sigmoid()
        x = x + self.out(y.flatten(2))
        gate, up = self.gate_up(self.post(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class HaruV4ForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = HaruV4Config
    base_model_prefix = "haru"
    _no_split_modules = ["HaruLayer"]
    _supports_cache_class = True

    def __init__(self, config):
        super().__init__(config)
        self.embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList(
            HaruLayer(config, final=i == config.num_hidden_layers - 1) for i in range(config.num_hidden_layers)
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=1e-6)
        self.post_init()

    def get_input_embeddings(self):
        return self.embedding

    def set_input_embeddings(self, value):
        self.embedding = value

    def get_output_embeddings(self):
        # The vocabulary projection uses the input table directly.
        return None

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        return_dict=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        if labels is not None and (not isinstance(logits_to_keep, int) or logits_to_keep):
            raise ValueError("Labels need the full output sequence")
        x = self.embedding(input_ids) if inputs_embeds is None else inputs_embeds
        batch, length, _ = x.shape
        if use_cache is None:
            use_cache = self.config.use_cache and labels is None
        if past_key_values is not None and not use_cache:
            raise ValueError("Past states require use_cache=True")
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        total = past + length
        if not length or total > self.config.max_position_embeddings:
            raise ValueError("Input and cached tokens must fit the Haru context")
        steps = torch.arange(past, total, device=x.device)
        mask = None
        if past or attention_mask is not None:
            mask = (torch.arange(total, device=x.device)[None, :] <= steps[:, None])[None, None]
        if attention_mask is not None:
            if attention_mask.shape != (batch, total):
                raise ValueError("Provide a 2D attention mask covering the full sequence")
            mask = mask & attention_mask[:, None, None, :].bool()
            if position_ids is None:
                position_ids = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)[:, -length:]
        if position_ids is None:
            position_ids = steps.unsqueeze(0)
        rotary = self.config.head_dim // 2
        freq = 10000 ** (-torch.arange(0, rotary, 2, device=x.device).float() / rotary)
        angles = position_ids[:, None, :, None].float() * freq
        rope = (angles.cos(), angles.sin())
        for i, layer in enumerate(self.blocks):
            x = layer(x, rope, mask, past_key_values, i)
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = F.linear(self.norm(x[:, keep]), self.embedding.weight)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, self.config.vocab_size), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        result = CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=past_key_values)
        return result.to_tuple() if return_dict is False else result


HaruV4ForCausalLM.register_for_auto_class("AutoModelForCausalLM")
