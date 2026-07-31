"""
models/baselines.py
-------------------
External baseline models used for comparison against VelocityMamba.

Models:
  - LSTMLanguageModel    : 2-layer LSTM with tied embeddings
  - GRULanguageModel     : 2-layer GRU with tied embeddings
  - SmallTransformerLM   : Causal Transformer with learned positional embeddings

All models share the same forward interface:
    forward(input_ids, role_labels=None) -> dict with keys:
        "logits"     : (B, L, vocab_size)
        "lm_loss"    : scalar cross-entropy loss  (if role_labels provided)
        "total_loss" : same as lm_loss (baselines have no auxiliary loss)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import BaseModel

# Maximum sequence length used when building the Transformer positional embedding table.
BENCH_MAX_SEQ = 512


# ──────────────────────────────────────────────────────────────────────────────
# LSTM
# ──────────────────────────────────────────────────────────────────────────────

class LSTMLanguageModel(BaseModel):
    """Two-layer LSTM language model with weight-tied output projection."""

    def __init__(self, vocab_size: int, d_model: int = 140,
                 n_layers: int = 2, dropout: float = 0.1, **kw):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.lstm = nn.LSTM(
            d_model, d_model, num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight   # weight tying

    def forward(self, input_ids: torch.Tensor, role_labels=None):
        h, _ = self.lstm(self.embed(input_ids))
        logits = self.lm_head(self.norm_f(h)).float().clamp(-100., 100.)
        out = {"logits": logits}
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor,
                 max_new_tokens: int = 30, temperature: float = 0.8, top_k: int = 40):
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            h, _ = self.lstm(self.embed(ids))
            logits = self.lm_head(self.norm_f(h)).float()[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")
            ids = torch.cat([ids, torch.multinomial(torch.softmax(logits, -1), 1)], dim=-1)
        return ids


# ──────────────────────────────────────────────────────────────────────────────
# GRU
# ──────────────────────────────────────────────────────────────────────────────

class GRULanguageModel(BaseModel):
    """Two-layer GRU language model with weight-tied output projection."""

    def __init__(self, vocab_size: int, d_model: int = 140,
                 n_layers: int = 2, dropout: float = 0.1, **kw):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.gru = nn.GRU(
            d_model, d_model, num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight   # weight tying

    def forward(self, input_ids: torch.Tensor, role_labels=None):
        h, _ = self.gru(self.embed(input_ids))
        logits = self.lm_head(self.norm_f(h)).float().clamp(-100., 100.)
        out = {"logits": logits}
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor,
                 max_new_tokens: int = 30, temperature: float = 0.8, top_k: int = 40):
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            h, _ = self.gru(self.embed(ids))
            logits = self.lm_head(self.norm_f(h)).float()[:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")
            ids = torch.cat([ids, torch.multinomial(torch.softmax(logits, -1), 1)], dim=-1)
        return ids


# ──────────────────────────────────────────────────────────────────────────────
# Transformer (small, causal)
# ──────────────────────────────────────────────────────────────────────────────

class _TransformerBlock(nn.Module):
    """Single causal Transformer block: pre-norm, multi-head self-attention + FFN."""

    def __init__(self, d_model: int, nheads: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nheads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_mask=None):
        L = x.shape[1]
        if attn_mask is None:
            attn_mask = torch.triu(
                torch.full((L, L), float("-inf"), device=x.device), diagonal=1
            )
        n = self.norm1(x)
        r, _ = self.attn(n, n, n, attn_mask=attn_mask, need_weights=False)
        x = x + r
        x = x + self.ff(self.norm2(x))
        return x


class SmallTransformerLM(BaseModel):
    """
    Small causal Transformer language model with learned positional embeddings.

    Comparable parameter count to the Mamba models for a fair ablation.
    """

    def __init__(self, vocab_size: int, d_model: int = 96, n_layers: int = 2,
                 nheads: int = 4, max_len: int = BENCH_MAX_SEQ,
                 dropout: float = 0.1, **kw):
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [_TransformerBlock(d_model, nheads, dropout) for _ in range(n_layers)]
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight   # weight tying

    def forward(self, input_ids: torch.Tensor, role_labels=None):
        B, L = input_ids.shape
        if L > self.max_len:
            input_ids = input_ids[:, :self.max_len]
            B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        h = self.embed(input_ids) + self.pos_emb(pos)
        mask = torch.triu(torch.full((L, L), float("-inf"), device=input_ids.device), diagonal=1)
        for blk in self.blocks:
            h = blk(h, attn_mask=mask)
        logits = self.lm_head(self.norm_f(h)).float().clamp(-100., 100.)
        out = {"logits": logits}
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor,
                 max_new_tokens: int = 30, temperature: float = 0.8, top_k: int = 40):
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            out = self.forward(ids)
            logits = out["logits"][:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")
            ids = torch.cat([ids, torch.multinomial(torch.softmax(logits, -1), 1)], dim=-1)
        return ids
