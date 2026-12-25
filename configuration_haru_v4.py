"""Configuration shared by the two Korean Haru v4 story models."""

from transformers import PretrainedConfig


class HaruV4Config(PretrainedConfig):
    model_type = "haru_v4"

    def __init__(
        self,
        vocab_size=8192,
        hidden_size=384,
        intermediate_size=976,
        num_hidden_layers=11,
        num_attention_heads=12,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        use_cache=True,
        final_channel_gate=False,
        **kwargs,
    ):
        kwargs.setdefault("pad_token_id", 0)
        kwargs.setdefault("eos_token_id", 1)
        kwargs.setdefault("tie_word_embeddings", True)
        super().__init__(**kwargs)
        if not self.tie_word_embeddings:
            raise ValueError("Haru ties the input and output embedding weights")
        if (
            min(
                vocab_size,
                hidden_size,
                intermediate_size,
                num_hidden_layers,
                num_attention_heads,
                num_key_value_heads,
                max_position_embeddings,
            )
            <= 0
        ):
            raise ValueError("Haru dimensions must be positive")
        if hidden_size % (4 * num_attention_heads) or num_attention_heads % num_key_value_heads:
            raise ValueError("Expected whole query groups and pairs in the rotary half of each head")
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.use_cache = use_cache
        if type(final_channel_gate) is not bool or (final_channel_gate and num_attention_heads % 2):
            raise ValueError("The final channel gate requires an even number of query heads")
        self.final_channel_gate = final_channel_gate


HaruV4Config.register_for_auto_class()
