"""
models/baselines.py
-------------------
Baseline language models for comparison against VelocityMamba.

Includes:
  - LSTMLanguageModel: 2-layer LSTM with tied embeddings
  - GRULanguageModel: 2-layer GRU with tied embeddings
  - SmallTransformerLM: Causal Transformer with learned positional embeddings
  - MambaOfficialBaseline: Surrogate Mamba-3 model without syntax gate (gate_type='none')
  - RWKVSmallLM / RWKVLanguageModel: RWKV recurrent language models
"""

import math
from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.base import BaseModel, RMSNorm, ModelOutput
from models.mamba_block import Mamba3SurrogateBlock

BENCH_MAX_SEQ = 1024


# ──────────────────────────────────────────────────────────────────────────────
# LSTM
# ──────────────────────────────────────────────────────────────────────────────

class LSTMLanguageModel(BaseModel):
    """Two-layer LSTM language model with weight-tied output projection."""
    def __init__(self, vocab_size: int, d_model: int = 140, n_layers: int = 2,
                 dropout: float = 0.1, **kw):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.lstm = nn.LSTM(
            d_model, d_model, num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor, role_labels: Optional[torch.Tensor] = None) -> ModelOutput:
        h, _ = self.lstm(self.embed(input_ids))
        logits = self.lm_head(self.norm_f(h)).float().clamp(-100.0, 100.0)
        out = ModelOutput({"logits": logits})
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out


# ──────────────────────────────────────────────────────────────────────────────
# GRU
# ──────────────────────────────────────────────────────────────────────────────

class GRULanguageModel(BaseModel):
    """Two-layer GRU language model with weight-tied output projection."""
    def __init__(self, vocab_size: int, d_model: int = 140, n_layers: int = 2,
                 dropout: float = 0.1, **kw):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.gru = nn.GRU(
            d_model, d_model, num_layers=n_layers, batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor, role_labels: Optional[torch.Tensor] = None) -> ModelOutput:
        h, _ = self.gru(self.embed(input_ids))
        logits = self.lm_head(self.norm_f(h)).float().clamp(-100.0, 100.0)
        out = ModelOutput({"logits": logits})
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Transformer (Causal)
# ──────────────────────────────────────────────────────────────────────────────

class SmallTransformerLM(BaseModel):
    """Small causal Transformer language model with learned positional embeddings."""
    def __init__(self, vocab_size: int, d_model: int = 96, n_layers: int = 2,
                 nheads: int = 4, max_len: int = BENCH_MAX_SEQ,
                 dropout: float = 0.1, **kw):
        super().__init__()
        self.max_len = max_len
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, nheads, dim_feedforward=4 * d_model, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor, role_labels: Optional[torch.Tensor] = None) -> ModelOutput:
        B, L = input_ids.shape
        if L > self.max_len:
            input_ids = input_ids[:, :self.max_len]
            B, L = input_ids.shape
        pos = torch.arange(L, device=input_ids.device).unsqueeze(0)
        h = self.embed(input_ids) + self.pos_emb(pos)
        mask = torch.triu(torch.full((L, L), float("-inf"), device=input_ids.device), diagonal=1)
        h = self.encoder(h, mask=mask, is_causal=True)
        logits = self.lm_head(self.norm_f(h)).float().clamp(-100.0, 100.0)
        out = ModelOutput({"logits": logits})
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out


# ──────────────────────────────────────────────────────────────────────────────
# Mamba Official Baseline (Surrogate Mamba without Syntax Gate)
# ──────────────────────────────────────────────────────────────────────────────

class MambaOfficialBaseline(BaseModel):
    """Surrogate Mamba baseline without syntax gate (gate_type='none')."""
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 2,
                 d_state: int = 16, expand: int = 2, headdim: int = 32, **kw):
        super().__init__()
        self._embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self._embed.weight, std=0.02)
        self._layers = nn.ModuleList([
            Mamba3SurrogateBlock(
                d_model=d_model, d_state=d_state, expand=expand,
                headdim=headdim, gate_type="none"
            )
            for _ in range(n_layers)
        ])
        self._norm = RMSNorm(d_model)
        self._head = nn.Linear(d_model, vocab_size, bias=False)
        self._head.weight = self._embed.weight

    def forward(self, input_ids: torch.Tensor, role_labels: Optional[torch.Tensor] = None) -> ModelOutput:
        h = self._embed(input_ids)
        for layer in self._layers:
            h, _ = layer(h, None)
        logits = self._head(self._norm(h)).float().clamp(-100.0, 100.0)
        out = ModelOutput({"logits": logits})
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out


# ──────────────────────────────────────────────────────────────────────────────
# RWKV-4 Baseline Models
# ──────────────────────────────────────────────────────────────────────────────

class RWKVTimeMix_Weak(nn.Module):
    def __init__(self, d_model: int, layer_id: int = 0):
        super().__init__()
        inner = max(d_model // 2, 8)
        self.time_decay = nn.Parameter(torch.ones(inner) * -1.0)
        self.time_first = nn.Parameter(torch.zeros(inner))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.time_mix_k = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.time_mix_v = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.key = nn.Linear(d_model, inner, bias=False)
        self.value = nn.Linear(d_model, inner, bias=False)
        self.receptance = nn.Linear(d_model, inner, bias=False)
        self.output = nn.Linear(inner, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        B, L, D = x.shape
        xx = torch.cat([torch.zeros(B, 1, D, device=x.device), x[:, :-1]], dim=1)
        xr = x * self.time_mix_r + xx * (1.0 - self.time_mix_r)
        xk = x * self.time_mix_k + xx * (1.0 - self.time_mix_k)
        xv = x * self.time_mix_v + xx * (1.0 - self.time_mix_v)
        r = torch.sigmoid(self.receptance(xr))
        k = self.key(xk)
        v = self.value(xv)
        w = -torch.exp(self.time_decay.float()).clamp(-8.0, -0.01)
        u = self.time_first.float()
        inner = k.shape[-1]
        aa = torch.zeros(B, inner, device=x.device, dtype=torch.float32)
        bb = torch.zeros(B, inner, device=x.device, dtype=torch.float32)
        pp = torch.full((B, inner), -1e38, device=x.device, dtype=torch.float32)
        wkv_out = torch.zeros(B, L, inner, device=x.device, dtype=torch.float32)

        for t in range(L):
            kt = k[:, t]
            vt = v[:, t]
            q = torch.maximum(pp + w, kt + u)
            num_t = torch.exp(pp + w - q) * aa + torch.exp(kt + u - q) * vt
            den_t = torch.exp(pp + w - q) * bb + torch.exp(kt + u - q)
            wkv_out[:, t] = num_t / (den_t.clamp(min=1e-8))
            q2 = torch.maximum(pp + w, kt)
            aa = torch.exp(pp + w - q2) * aa + torch.exp(kt - q2) * vt
            bb = torch.exp(pp + w - q2) * bb + torch.exp(kt - q2)
            pp = q2

        return self.output(r * wkv_out)


class RWKVChannelMix_Weak(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        hidden = max(d_model // 2, 8)
        self.time_mix_k = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.time_mix_r = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        self.key = nn.Linear(d_model, hidden, bias=False)
        self.receptance = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        B, L, D = x.shape
        xx = torch.cat([torch.zeros(B, 1, D, device=x.device), x[:, :-1]], dim=1)
        xk = x * self.time_mix_k + xx * (1.0 - self.time_mix_k)
        xr = x * self.time_mix_r + xx * (1.0 - self.time_mix_r)
        r = torch.sigmoid(self.receptance(xr))
        k = torch.square(torch.relu(self.key(xk)))
        return r * self.value(k)


class RWKVBlock_Weak(nn.Module):
    def __init__(self, d_model: int, layer_id: int = 0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.time_mix = RWKVTimeMix_Weak(d_model, layer_id)
        self.chan_mix = RWKVChannelMix_Weak(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        x = x + self.time_mix(self.ln1(x)).to(dt)
        x = x + self.chan_mix(self.ln2(x)).to(dt)
        return x


class RWKVSmallLM(BaseModel):
    """Lightweight RWKV language model for rapid multi-seed sweeps."""
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 2, **kw):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RWKVBlock_Weak(d_model, i) for i in range(n_layers)])
        self.ln_out = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor, role_labels: Optional[torch.Tensor] = None) -> ModelOutput:
        h = self.embed(input_ids).float()
        for blk in self.blocks:
            h = blk(h)
        logits = self.lm_head(self.ln_out(h)).float().clamp(-100.0, 100.0)
        out = ModelOutput({"logits": logits})
        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(sl.view(-1, sl.size(-1)), tl.view(-1), ignore_index=0)
            out["lm_loss"] = lm_loss
            out["total_loss"] = lm_loss
        return out


# Alias RWKVLanguageModel to RWKVSmallLM for backward compatibility
RWKVLanguageModel = RWKVSmallLM
