import math
import torch
import torch.nn as nn

from typing import Optional

class InputProjection(nn.Module):
    """
    Projects raw market features (num_assets) into the Transformer space (d_model).
    Input shape:  (batch, seq_len, num_assets)
    Output shape: (batch, seq_len, d_model)
    """
    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, d_model)

    def forward(self, x):
        return self.linear(x)


class FinancialTimeEncoding(nn.Module):
    """
    Fixed sinusoidal time encoding.
    Adds a position signal so the model knows day 1, day 2, day 3, ...
    """
    def __init__(self, d_model: int, lookback_days: int, dropout: float = 0.1):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError("d_model must be even for sinusoidal positional encoding.")

        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(lookback_days, d_model)
        position = torch.arange(0, lookback_days, dtype=torch.float32).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)  # (1, lookback_days, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class FinanceLayerNorm(nn.Module):
    """
    Proper LayerNorm for the last dimension.
    Replaces the scalar alpha/bias version from your draft.
    """
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x):
        return self.norm(x)


class PortfolioFeedForward(nn.Module):
    """
    Position-wise feed-forward network.
    """
    def __init__(self, d_model: int, d_hidden: int, dropout: float = 0.1):
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_hidden)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_hidden, d_model)

    def forward(self, x):
        x = self.linear_1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear_2(x)
        return x


class PortfolioAttention(nn.Module):
    """
    Multi-head self-attention.
    Input:  (batch, seq_len, d_model)
    Output: (batch, seq_len, d_model)
    """
    def __init__(self, d_model: int, h: int, dropout: float):
        super().__init__()
        self.d_model = d_model
        self.h = h

        if d_model % h != 0:
            raise ValueError("d_model must be divisible by number of heads.")

        self.d_k = d_model // h

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)

        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.attention_scores = None

    @staticmethod
    def attention(query, key, value, mask=None, dropout=None):
        d_k = query.shape[-1]

        scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)

        weights = torch.softmax(scores, dim=-1)

        if dropout is not None:
            weights = dropout(weights)

        return weights @ value, weights

    def forward(self, q, k, v, mask=None):
        batch_size, seq_len, _ = q.shape

        query = self.w_q(q)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(batch_size, seq_len, self.h, self.d_k).transpose(1, 2)
        key = key.view(batch_size, seq_len, self.h, self.d_k).transpose(1, 2)
        value = value.view(batch_size, seq_len, self.h, self.d_k).transpose(1, 2)

        x, self.attention_scores = PortfolioAttention.attention(
            query, key, value, mask, self.dropout
        )

        x = x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        return self.w_o(x)


class PortfolioResidualConnection(nn.Module):
    """
    Pre-norm residual connection:
    x + Dropout(Sublayer(LayerNorm(x)))
    """
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = FinanceLayerNorm(d_model)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class PortfolioEncoderBlock(nn.Module):
    def __init__(self, attention_block, feed_forward_block, d_model: int, dropout: float):
        super().__init__()
        self.attention_block = attention_block
        self.feed_forward_block = feed_forward_block

        self.residual_connections = nn.ModuleList([
            PortfolioResidualConnection(d_model, dropout),
            PortfolioResidualConnection(d_model, dropout),
        ])

    def forward(self, x, mask=None):
        x = self.residual_connections[0](
            x, lambda y: self.attention_block(y, y, y, mask)
        )
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class PortfolioEncoder(nn.Module):
    def __init__(self, layers: nn.ModuleList, d_model: int):
        super().__init__()
        self.layers = layers
        self.norm = FinanceLayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class PortfolioOutputHead(nn.Module):
    """
    Converts the final encoder representation into raw asset scores.
    IMPORTANT: returns logits, not softmax weights.
    """
    def __init__(self, d_model: int, num_assets: int):
        super().__init__()
        self.proj = nn.Linear(d_model, num_assets)

    def forward(self, x):
        # Use the last time step summary
        summary = x[:, -1, :]  # (batch, d_model)
        logits = self.proj(summary)  # (batch, num_assets)
        return logits


class PortfolioTransformer(nn.Module):
    """
    Full finance model:
    input -> projection -> positional encoding -> encoder -> output logits
    """
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        seq_len: int,
        d_model: int,
        n_heads: int,
        num_layers: int,
        dropout: float = 0.1,

        d_ff: Optional[int] = None,
    ):
        super().__init__()

        if d_ff is None:
            d_ff = 4 * d_model

        self.input_projection = InputProjection(input_dim, d_model)
        self.time_encoding = FinancialTimeEncoding(d_model, seq_len, dropout)

        layers = nn.ModuleList([
            PortfolioEncoderBlock(
                attention_block=PortfolioAttention(d_model, n_heads, dropout),
                feed_forward_block=PortfolioFeedForward(d_model, d_ff, dropout),
                d_model=d_model,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

        self.encoder = PortfolioEncoder(layers, d_model)
        self.output_head = PortfolioOutputHead(d_model, output_dim)

    def forward(self, x, mask=None):
        x = self.input_projection(x)
        x = self.time_encoding(x)
        x = self.encoder(x, mask)
        logits = self.output_head(x)
        return logits

    @torch.no_grad()
    def predict_weights(self, x, mask=None):
        logits = self.forward(x, mask)
        return torch.softmax(logits, dim=-1)


def build_portfolio_transformer(
    input_dim: int,
    output_dim: int,
    seq_len: int,
    d_model: int,
    n_heads: int,
    num_layers: int,
    dropout: float = 0.1,
    d_ff: Optional[int] = None,
):
    return PortfolioTransformer(
        input_dim=input_dim,
        output_dim=output_dim,
        seq_len=seq_len,
        d_model=d_model,
        n_heads=n_heads,
        num_layers=num_layers,
        dropout=dropout,
        d_ff=d_ff,
    )