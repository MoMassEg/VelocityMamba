"""
ablate.py
---------
EXP-06: SDG Component-Isolation Ablation Matrix.

Runs a full 2-setting × 9-variant grid (V0–V8), each over 5 fixed seeds,
as described in Section 6 of the paper. Results are written to
results/tables/ablation_results.csv and a per-variant summary is printed.

Usage:
    python ablate.py                           # uses configs/ablation.yaml
    python ablate.py configs/ablation.yaml     # explicit config
"""

import os
import sys
import csv
import math
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict
from torch.utils.data import DataLoader

# ── project imports ────────────────────────────────────────────────────────────
from data.mbpp import (
    load_all_mbpp_snippets, Vocabulary,
    tokenize_python, assign_syntax_roles, snippet_level_split,
)
from models.mamba_block import SyntaxGatedMamba3LM
from train import (
    PythonCodeDataset, set_seed, train_one_model,
    compute_perplexity,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = "results"
ABL_CSV = os.path.join(RESULTS_DIR, "tables", "ablation_results.csv")


# ── additional gate types needed only for ablation ─────────────────────────────
# 'shuffled' is in models/gates.py.
# The ablation-only variants (velocity_only, sdg_nod, content_only, frozen_emb)
# are defined and registered here so models/gates.py stays uncluttered.

def _register_extra_gates():
    """Extend GATE_REGISTRY with ablation-only gate variants."""
    from models.gates import GATE_REGISTRY, GateHead_SDG_v2

    if "velocity_only" in GATE_REGISTRY:
        return   # already registered

    # ── V3: role embedding without velocity delta (sdg_nod) ───────────────────
    class GateHead_SDG_NoDelta(GateHead_SDG_v2):
        """FullSDG minus the velocity/delta signal: gate uses h + e_t only."""
        def __init__(self, d_model, nheads, num_roles, gate_strength, role_dim=64, **kw):
            super().__init__(d_model, nheads, num_roles, gate_strength, role_dim=role_dim, **kw)
            # Replace gate_proj to accept d_model + role_dim (no delta term)
            gate_in = d_model + role_dim
            self.gate_proj = nn.Sequential(
                nn.Linear(gate_in, max(64, gate_in // 2)), nn.SiLU(),
                nn.LayerNorm(max(64, gate_in // 2)),
                nn.Linear(max(64, gate_in // 2), nheads))

        def forward(self, h, role_labels=None):
            logits, e_t, _ = self._soft_emb(h)
            gate = torch.sigmoid(
                self.gate_proj(torch.cat([h.float(), e_t], dim=-1)).clamp(-10., 10.)
            ).to(h.dtype)
            r_syntax = self.syntax_res_norm(self.syntax_res_proj(e_t).to(h.dtype))
            return gate, r_syntax, logits

    # ── V4: velocity only — no discrete role embedding in gate input ──────────
    class GateHead_VelocityOnly(nn.Module):
        """Gate driven by content + velocity delta only — no role embeddings."""
        def __init__(self, d_model, nheads, num_roles, gate_strength, role_dim=64, **kw):
            super().__init__()
            self.role_dim = role_dim
            self.ema_alpha = 0.3
            h_dim = max(64, d_model // 2)
            # lightweight projection to produce a role-dim vector (no discrete roles)
            self.proj = nn.Sequential(
                nn.Linear(d_model, h_dim), nn.GELU(),
                nn.LayerNorm(h_dim), nn.Linear(h_dim, role_dim))
            gate_in = d_model + role_dim
            self.gate_proj = nn.Sequential(
                nn.Linear(gate_in, max(64, gate_in // 2)), nn.SiLU(),
                nn.LayerNorm(max(64, gate_in // 2)),
                nn.Linear(max(64, gate_in // 2), nheads))
            self.gate_strength = nn.Parameter(gate_strength.clone())

        def forward(self, h, role_labels=None):
            B, L, _ = h.shape
            e_t = self.proj(h.float())
            ema_prev = torch.zeros(B, 1, self.role_dim, device=h.device, dtype=torch.float32)
            delta_list = []
            for t in range(L):
                et = e_t[:, t:t + 1, :]
                delta_list.append(et - ema_prev.detach())
                ema_prev = (self.ema_alpha * et + (1 - self.ema_alpha) * ema_prev).detach()
            delta = torch.cat(delta_list, dim=1)
            gate = torch.sigmoid(
                self.gate_proj(torch.cat([h.float(), delta], dim=-1)).clamp(-10., 10.)
            ).to(h.dtype)
            return gate, torch.zeros_like(h), None

    # ── V1: content-only gate — no role information at all ────────────────────
    class GateHead_ContentOnly(nn.Module):
        """Gate driven purely by hidden state, no role information."""
        def __init__(self, d_model, nheads, num_roles, gate_strength, **kw):
            super().__init__()
            self.gate_proj = nn.Sequential(
                nn.Linear(d_model, max(64, d_model // 2)), nn.SiLU(),
                nn.Linear(max(64, d_model // 2), nheads))

        def forward(self, h, role_labels=None):
            gate = torch.sigmoid(
                self.gate_proj(h.float()).clamp(-10., 10.)
            ).to(h.dtype)
            return gate, torch.zeros_like(h), None

    # ── V7: frozen role embeddings ─────────────────────────────────────────────
    class GateHead_FrozenRoleEmb(GateHead_SDG_v2):
        """Full SDG with frozen role-embedding weights (no fine-tuning of emb)."""
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            self.role_emb.weight.requires_grad_(False)

    GATE_REGISTRY["velocity_only"] = GateHead_VelocityOnly
    GATE_REGISTRY["sdg_nod"]       = GateHead_SDG_NoDelta
    GATE_REGISTRY["content_only"]  = GateHead_ContentOnly
    GATE_REGISTRY["frozen_emb"]    = GateHead_FrozenRoleEmb
    # 'shuffled' (V8) is already in GATE_REGISTRY from models/gates.py


# ── CSV helpers ────────────────────────────────────────────────────────────────

def _ensure_csv(path: str, fieldnames: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

def _append_csv(row: dict, path: str):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writerow(row)


# ── main ablation runner ───────────────────────────────────────────────────────

def run_ablation(config_path: str = "configs/ablation.yaml"):
    """
    Run the full SDG component-isolation ablation matrix.

    For each (setting, variant, seed) triple:
      1. Build a SyntaxGatedMamba3LM with the specified gate_type / aux_lambda.
      2. Train for `epochs` epochs (early stopping with `patience`).
      3. Record mean validation PPL across seeds.
    """
    _register_extra_gates()   # ensure ablation gate types are in the registry

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # ── data ──────────────────────────────────────────────────────────────────
    snippets, task_ids = load_all_mbpp_snippets()
    vocab = Vocabulary(snippets)

    # shared model architecture parameters
    arch = dict(
        vocab_size=vocab.vocab_size,
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 2),
        d_state=cfg.get("d_state", 16),
        headdim=cfg.get("headdim", 32),
        expand=cfg.get("expand", 2),
        label_smoothing=cfg.get("label_smoothing", 0.05),
    )

    train_cfg = dict(
        epochs=cfg.get("epochs", 20),
        base_lr=cfg.get("base_lr", 3e-4),
        gate_lr_mult=cfg.get("gate_lr_mult", 3.0),
        grad_clip=cfg.get("grad_clip", 1.0),
        patience=cfg.get("patience", 5),
        warmup_frac=cfg.get("warmup_frac", 0.10),
        ema_decay=cfg.get("ema_decay", 0.995),
    )

    seeds: List[int] = cfg.get("seeds", [7, 13, 21, 42, 123])
    settings: List[dict] = cfg.get("settings", [])
    variants: List[dict] = cfg.get("variants", [])

    CSV_FIELDS = ["experiment", "setting_id", "lambda", "D_r", "variant_id",
                  "variant_name", "gate_type", "seed", "aux_lambda_actual",
                  "desc", "val_ppl_unsmoothed", "val_acc", "status"]
    _ensure_csv(ABL_CSV, CSV_FIELDS)

    summary: Dict[str, List[float]] = {}   # key → list of per-seed PPLs

    for setting in settings:
        s_id    = setting["id"]
        lam     = setting["aux_lambda"]
        dr      = setting["role_dim"]
        print(f"\n  Setting {s_id}: lambda={lam}  D_r={dr}")

        for variant in variants:
            v_id      = variant["id"]
            gate_type = variant["gate_type"]
            desc      = variant.get("desc", "")
            # Allow per-variant aux_lambda override (e.g. V5-FullSDG-NoAux, V8)
            v_lam = variant.get("aux_lambda_override", lam)
            key   = f"{s_id}-{v_id}"
            ppls: List[float] = []

            for seed in seeds:
                set_seed(seed)

                tr_snips, va_snips, _, _ = snippet_level_split(
                    snippets, task_ids, val_frac=0.15, seed=seed)
                tr_ds = PythonCodeDataset(tr_snips, vocab, seq_len=64,
                                          augment=True, seed=seed)
                va_ds = PythonCodeDataset(va_snips, vocab, seq_len=64,
                                          augment=False, seed=seed)
                nw = 2 if DEVICE == "cuda" else 0
                tr_ldr = DataLoader(tr_ds, batch_size=32, shuffle=True,
                                    num_workers=nw, pin_memory=(DEVICE == "cuda"))
                va_ldr = DataLoader(va_ds, batch_size=32, shuffle=False,
                                    num_workers=nw, pin_memory=(DEVICE == "cuda"))

                model = SyntaxGatedMamba3LM(
                    **arch, gate_type=gate_type, aux_lambda=v_lam, role_dim=dr
                ).to(DEVICE)

                train_one_model(model, tr_ldr, va_ldr, train_cfg, label=key)
                ppl = compute_perplexity(model, va_ldr, device=DEVICE)
                ppls.append(ppl)

                _append_csv({
                    "experiment": "EXP-06",
                    "setting_id": s_id,
                    "lambda": lam,
                    "D_r": dr,
                    "variant_id": v_id,
                    "variant_name": f"{s_id}-{v_id}",
                    "gate_type": gate_type,
                    "seed": seed,
                    "aux_lambda_actual": v_lam,
                    "desc": desc,
                    "val_ppl_unsmoothed": round(ppl, 4),
                    "val_acc": "N/A",
                    "status": "completed",
                }, ABL_CSV)

            mu = float(np.mean(ppls))
            se = float(np.std(ppls, ddof=1)) if len(ppls) > 1 else 0.
            summary[key] = ppls
            print(f"    {key:<28}  μPPL={mu:.2f}±{se:.2f}  {desc}")

    print(f"\n[ablate] ✓ Results saved to {ABL_CSV}")
    return summary


if __name__ == "__main__":
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "configs/ablation.yaml"
    run_ablation(cfg_path)
