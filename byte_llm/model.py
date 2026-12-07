"""Byte-level multi-token language model.

    bytes -> ByteEncoder -> Embedding -> CausalConv -> Sequential(residual MLPs)
          -> N linear heads (each head = one softmax over 256 byte values)

Head k at position t predicts the byte at position t + k + 1, so a single forward
pass yields N future bytes. The only operator that mixes information across
positions is the causal convolution, so the whole network is causal.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_BYTES = 256  # every possible byte value is a token: 0..255


@dataclass
class ModelConfig:
    d_model: int = 256
    conv_kernel: int = 3
    conv_dilations: tuple[int, ...] = (1, 2, 4, 8)  # receptive field = 1 + (k-1)*sum(dilations)
    body: str = "mlp"  # "mlp", "lstm", "gru", "rnn" (tanh), or "transformer"
    mlp_depth: int = 4  # number of residual MLP blocks (body="mlp")
    mlp_mult: int = 4
    lstm_layers: int = 2  # number of stacked recurrent layers (any recurrent body)
    n_heads: int = 4  # attention heads (body="transformer"); d_model must be divisible by it
    n_predict: int = 4  # N: number of linear heads / softmaxes = bytes predicted per step
    dropout: float = 0.1
    block_size: int = 512  # max context length in bytes

    @property
    def receptive_field(self) -> int:
        return 1 + (self.conv_kernel - 1) * sum(self.conv_dilations)

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["conv_dilations"] = list(self.conv_dilations)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        d = dict(d)
        d["conv_dilations"] = tuple(d.get("conv_dilations", (1, 2, 4, 8)))
        return cls(**d)


class ByteEncoder:
    """Raw bytes <-> integer ids in [0, 255]. No tokenizer, no merges, no UNK."""

    vocab_size: int = NUM_BYTES

    @staticmethod
    def encode(data: str | bytes) -> torch.Tensor:
        if isinstance(data, str):
            data = data.encode("utf-8")
        return torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy()).long()

    @staticmethod
    def decode(ids: torch.Tensor | list[int]) -> bytes:
        if isinstance(ids, torch.Tensor):
            ids = ids.reshape(-1).tolist()
        return bytes(int(i) for i in ids)


class CausalConvLayer(nn.Module):
    """Pre-norm residual dilated causal 1D convolution (left-padded, never sees the future)."""

    def __init__(self, d: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.left_pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(d, d, kernel, dilation=dilation)  # no built-in padding
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        h = self.norm(x).transpose(1, 2)  # (B, D, T)
        h = self.conv(F.pad(h, (self.left_pad, 0)))  # (B, D, T)
        return x + self.drop(F.gelu(h.transpose(1, 2)))


class CausalConv(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.layers = nn.Sequential(
            *[
                CausalConvLayer(cfg.d_model, cfg.conv_kernel, dil, cfg.dropout)
                for dil in cfg.conv_dilations
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class ResidualMLP(nn.Module):
    def __init__(self, d: int, mult: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * mult)
        self.fc2 = nn.Linear(d * mult, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm(x)))))


class LSTMBody(nn.Module):
    """Recurrent replacement for the residual MLP stack. Causal by construction."""

    def __init__(self, d: int, layers: int, dropout: float):
        super().__init__()
        self.lstm = nn.LSTM(
            d, d, num_layers=layers, batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        h, _ = self.lstm(x)
        return self.norm(x + h)


class RecurrentBody(nn.Module):
    """GRU or vanilla RNN body. Same residual + LayerNorm wrapper as LSTMBody. Causal."""

    def __init__(self, kind: str, d: int, layers: int, dropout: float):
        super().__init__()
        if kind == "gru":
            self.cell = nn.GRU(d, d, num_layers=layers, batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        elif kind == "rnn":
            self.cell = nn.RNN(d, d, num_layers=layers, nonlinearity="tanh", batch_first=True,
                               dropout=dropout if layers > 1 else 0.0)
        else:
            raise ValueError(f"unknown recurrent body {kind!r}")
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        h, _ = self.cell(x)
        return self.norm(x + h)


class CausalSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, dropout: float):
        super().__init__()
        if d % n_heads:
            raise ValueError(f"d_model={d} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )  # (B, heads, T, head_dim)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class TransformerBlock(nn.Module):
    """Pre-norm block: causal self-attention, then a feed-forward layer. Both residual."""

    def __init__(self, d: int, n_heads: int, mult: int, dropout: float):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = CausalSelfAttention(d, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d * mult)
        self.fc2 = nn.Linear(d * mult, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class TransformerBody(nn.Module):
    """`mlp_depth` blocks with learned positions (up to block_size). Causal."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.pos = nn.Embedding(cfg.block_size, d)
        self.blocks = nn.Sequential(*[
            TransformerBlock(d, cfg.n_heads, cfg.mlp_mult, cfg.dropout)
            for _ in range(cfg.mlp_depth)
        ])
        self.norm = nn.LayerNorm(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, T, D)
        T = x.size(1)
        if T > self.pos.num_embeddings:
            raise ValueError(f"sequence length {T} exceeds block_size {self.pos.num_embeddings}")
        x = x + self.pos(torch.arange(T, device=x.device))
        return self.norm(self.blocks(x))


class ByteMultiTokenLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d, n = cfg.d_model, cfg.n_predict
        self.embed = nn.Embedding(NUM_BYTES, d)
        self.conv = CausalConv(cfg)
        if cfg.body == "mlp":
            self.body = nn.Sequential(
                *[ResidualMLP(d, cfg.mlp_mult, cfg.dropout) for _ in range(cfg.mlp_depth)],
                nn.LayerNorm(d),
            )
        elif cfg.body == "lstm":
            self.body = LSTMBody(d, cfg.lstm_layers, cfg.dropout)
        elif cfg.body in ("gru", "rnn"):
            self.body = RecurrentBody(cfg.body, d, cfg.lstm_layers, cfg.dropout)
        elif cfg.body == "transformer":
            self.body = TransformerBody(cfg)
        else:
            raise ValueError(
                f"unknown body {cfg.body!r}; use 'mlp', 'lstm', 'gru', 'rnn', or 'transformer'"
            )
        # N independent linear outputs, fused into one matmul for speed:
        # output columns [k*256:(k+1)*256] are the logits of head k (= nn.Linear(d, 256) #k).
        self.heads = nn.Linear(d, n * NUM_BYTES)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) int64 byte ids -> logits: (B, T, N, 256)."""
        B, T = idx.shape
        h = self.embed(idx)
        h = self.conv(h)
        h = self.body(h)
        return self.heads(h).view(B, T, self.cfg.n_predict, NUM_BYTES)
