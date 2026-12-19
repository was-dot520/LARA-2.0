
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# LARA 2.0 — CONFIGURATION
# ==========================================

@dataclass
class LaraConfig:
    vocab_size: int = 8000
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    max_seq_len: int = 512
    dropout: float = 0.1
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive")

        if self.d_model <= 0:
            raise ValueError("d_model must be positive")

        if self.n_layers <= 0:
            raise ValueError("n_layers must be positive")

        if self.n_heads <= 0:
            raise ValueError("n_heads must be positive")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads"
            )

        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError(
                "Head dimension must be even for RoPE"
            )


# ==========================================
# RMS NORMALIZATION
# ==========================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()

        variance = x.pow(2).mean(
            dim=-1,
            keepdim=True
        )

        x = x * torch.rsqrt(
            variance + self.eps
        )

        return self.weight * x.to(dtype)


# ==========================================
# ROTARY POSITION EMBEDDINGS
# ==========================================

class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta=10000.0):
        super().__init__()

        inv_freq = 1.0 / (
            theta ** (
                torch.arange(0, head_dim, 2).float()
                / head_dim
            )
        )

        self.register_buffer(
            "inv_freq",
            inv_freq,
            persistent=False
        )

    def forward(self, x):
        seq_len = x.size(-2)

        positions = torch.arange(
            seq_len,
            device=x.device,
            dtype=self.inv_freq.dtype
        )

        frequencies = torch.outer(
            positions,
            self.inv_freq
        )

        cos = frequencies.cos().repeat_interleave(
            2,
            dim=-1
        )

        sin = frequencies.sin().repeat_interleave(
            2,
            dim=-1
        )

        return (
            cos.unsqueeze(0).unsqueeze(0),
            sin.unsqueeze(0).unsqueeze(0)
        )


def apply_rotary(x, cos, sin):
    even = x[..., 0::2]
    odd = x[..., 1::2]

    rotated = torch.stack(
        (-odd, even),
        dim=-1
    ).flatten(-2)

    return x * cos + rotated * sin


# ==========================================
# SELF ATTENTION
# ==========================================

class LaraAttention(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout

        self.qkv = nn.Linear(
            config.d_model,
            config.d_model * 3,
            bias=False
        )

        self.output = nn.Linear(
            config.d_model,
            config.d_model,
            bias=False
        )

        self.rotary = RotaryEmbedding(
            self.head_dim,
            config.rope_theta
        )

    def forward(self, x, attention_mask=None):
        batch, seq_len, dim = x.shape

        qkv = self.qkv(x)

        qkv = qkv.view(
            batch,
            seq_len,
            3,
            self.n_heads,
            self.head_dim
        )

        qkv = qkv.permute(
            2, 0, 3, 1, 4
        )

        q, k, v = qkv.unbind(0)

        cos, sin = self.rotary(q)

        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        mask = None

        if attention_mask is not None:
            causal_mask = torch.ones(
                seq_len,
                seq_len,
                device=x.device,
                dtype=torch.bool
            ).tril()

            key_mask = attention_mask.bool()[
                :, None, None, :
            ]

            mask = (
                causal_mask[None, None, :, :]
                & key_mask
            )

        result = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=(
                self.dropout if self.training else 0.0
            ),
            is_causal=(
                attention_mask is None
            )
        )

        result = result.transpose(
            1, 2
        ).contiguous()

        result = result.view(
            batch,
            seq_len,
            dim
        )

        return self.output(result)


# ==========================================
# SWIGLU FEED FORWARD
# ==========================================

class LaraFeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()

        hidden_dim = config.d_model * 4

        self.gate = nn.Linear(
            config.d_model,
            hidden_dim,
            bias=False
        )

        self.up = nn.Linear(
            config.d_model,
            hidden_dim,
            bias=False
        )

        self.down = nn.Linear(
            hidden_dim,
            config.d_model,
            bias=False
        )

    def forward(self, x):
        return self.down(
            F.silu(self.gate(x)) * self.up(x)
        )


# ==========================================
# TRANSFORMER BLOCK
# ==========================================

class LaraBlock(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.attention_norm = RMSNorm(
            config.d_model
        )

        self.attention = LaraAttention(
            config
        )

        self.ffn_norm = RMSNorm(
            config.d_model
        )

        self.feed_forward = LaraFeedForward(
            config
        )

        self.dropout = nn.Dropout(
            config.dropout
        )

    def forward(self, x, attention_mask=None):
        x = x + self.dropout(
            self.attention(
                self.attention_norm(x),
                attention_mask
            )
        )

        x = x + self.dropout(
            self.feed_forward(
                self.ffn_norm(x)
            )
        )

        return x


# ==========================================
# LARA 2.0 — LANGUAGE MODEL
# ==========================================

class LaraModel(nn.Module):
    def __init__(self, config=None):
        super().__init__()

        self.config = config or LaraConfig()

        self.token_embedding = nn.Embedding(
            self.config.vocab_size,
            self.config.d_model
        )

        self.embedding_dropout = nn.Dropout(
            self.config.dropout
        )

        self.layers = nn.ModuleList([
            LaraBlock(self.config)
            for _ in range(self.config.n_layers)
        ])

        self.final_norm = RMSNorm(
            self.config.d_model
        )

        self.apply(self._initialize_weights)

        self.lm_head = nn.Linear(
            self.config.d_model,
            self.config.vocab_size,
            bias=False
        )

        self.lm_head.weight = (
            self.token_embedding.weight
        )

    def _initialize_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(
        self,
        input_ids,
        attention_mask=None,
        labels=None
    ):
        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [batch, sequence]"
            )

        if input_ids.size(1) == 0:
            raise ValueError(
                "input_ids cannot be empty"
            )

        if input_ids.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.size(1)} "
                f"exceeds maximum {self.config.max_seq_len}"
            )

        if attention_mask is not None:
            if attention_mask.shape != input_ids.shape:
                raise ValueError(
                    "attention_mask must have the same shape "
                    "as input_ids"
                )

        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError(
                    "labels must have the same shape "
                    "as input_ids"
                )

        x = self.token_embedding(input_ids)

        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(
                x,
                attention_mask
            )

        x = self.final_norm(x)

        logits = self.lm_head(x)

        loss = None

        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(
                    -1,
                    self.config.vocab_size
                ),
                shift_labels.view(-1),
                ignore_index=-100
            )

        return {
            "logits": logits,
            "loss": loss
        }

    def count_parameters(self):
        return sum(
            p.numel()
            for p in self.parameters()
            if p.requires_grad
        )
