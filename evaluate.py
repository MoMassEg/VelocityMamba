"""
evaluate.py
-----------
Stand-alone evaluation script for any trained VelocityMamba checkpoint.

Metrics reported:
  - Validation Perplexity (PPL)
  - Next-token accuracy
  - Syntax-role classification accuracy (VelocityMamba models only)
  - Throughput (tokens / second at batch=16, seq_len=64)

Usage:
    python evaluate.py                                       # default config + latest checkpoint
    python evaluate.py --config configs/best.yaml \\
                       --checkpoint results/checkpoints/VelocityMamba-tuned/seed42_best.pt
    python evaluate.py --model lstm --checkpoint results/checkpoints/LSTM/seed42_best.pt
"""

import os
import sys
import math
import argparse
import yaml
import torch
from torch.utils.data import DataLoader

# ── project imports ────────────────────────────────────────────────────────────
from data.mbpp import load_all_mbpp_snippets, Vocabulary, snippet_level_split
from models.mamba_block import SyntaxGatedMamba3LM
from models.baselines import LSTMLanguageModel, GRULanguageModel, SmallTransformerLM
from train import (
    PythonCodeDataset,
    compute_perplexity,
    compute_role_accuracy,
    measure_throughput,
    DEVICE,
)

BENCH_MAX_SEQ = 512

# ── model registry ─────────────────────────────────────────────────────────────
MODEL_REGISTRY = {
    "velocity_mamba":  SyntaxGatedMamba3LM,
    "lstm":            LSTMLanguageModel,
    "gru":             GRULanguageModel,
    "transformer":     SmallTransformerLM,
}


def _build_model(model_key: str, vocab_size: int, cfg: dict) -> torch.nn.Module:
    """Instantiate a model from the registry using values from the YAML config."""
    cls = MODEL_REGISTRY[model_key]

    if cls is SyntaxGatedMamba3LM:
        return cls(
            vocab_size=vocab_size,
            d_model=cfg.get("d_model", 128),
            n_layers=cfg.get("n_layers", 2),
            d_state=cfg.get("d_state", 16),
            headdim=cfg.get("headdim", 32),
            expand=cfg.get("expand", 2),
            gate_type=cfg.get("gate_type", "sdg"),
            aux_lambda=cfg.get("aux_lambda", 0.05),
            role_dim=cfg.get("role_dim", 16),
            label_smoothing=cfg.get("label_smoothing", 0.05),
        )
    elif cls is LSTMLanguageModel or cls is GRULanguageModel:
        return cls(
            vocab_size=vocab_size,
            d_model=cfg.get("d_model", 140),
            n_layers=cfg.get("n_layers", 2),
            dropout=cfg.get("dropout", 0.1),
        )
    elif cls is SmallTransformerLM:
        return cls(
            vocab_size=vocab_size,
            d_model=cfg.get("d_model", 96),
            n_layers=cfg.get("n_layers", 2),
            nheads=cfg.get("nheads", 4),
            max_len=BENCH_MAX_SEQ,
            dropout=cfg.get("dropout", 0.1),
        )
    else:
        raise ValueError(f"Unknown model class: {cls}")


def evaluate(
    config_path: str = "configs/default.yaml",
    checkpoint: Optional[str] = None,
    model_key: str = "velocity_mamba",
    seed: int = 42,
    batch: int = 32,
    seq_len: int = 64,
) -> dict:
    """
    Load a checkpoint and compute evaluation metrics on the validation split.

    Returns a dict with keys: ppl, accuracy, role_accuracy, throughput_tps.
    """
    # ── config ─────────────────────────────────────────────────────────────────
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # ── data ───────────────────────────────────────────────────────────────────
    snippets, task_ids = load_all_mbpp_snippets()
    vocab = Vocabulary(snippets)

    _, va_snips, _, _ = snippet_level_split(snippets, task_ids, val_frac=0.15, seed=seed)
    va_ds = PythonCodeDataset(va_snips, vocab, seq_len=seq_len, augment=False, seed=seed)
    va_ldr = DataLoader(va_ds, batch_size=batch, shuffle=False,
                        num_workers=0, pin_memory=(DEVICE == "cuda"))

    # ── model ──────────────────────────────────────────────────────────────────
    model = _build_model(model_key, vocab.vocab_size, cfg).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[eval]  model={model_key}  params={n_params:,}  device={DEVICE}")

    if checkpoint and os.path.exists(checkpoint):
        state = torch.load(checkpoint, map_location=DEVICE)
        model.load_state_dict(state)
        print(f"[eval]  loaded checkpoint: {checkpoint}")
    else:
        print("[eval]  WARNING: no checkpoint loaded — using random weights")

    # ── metrics ────────────────────────────────────────────────────────────────
    ppl = compute_perplexity(model, va_ldr, device=DEVICE)
    role_acc = compute_role_accuracy(model, va_ldr, device=DEVICE)
    tps, lat_ms = measure_throughput(model, vocab.vocab_size, seq_len=64, batch=16)

    # next-token accuracy
    model.eval()
    corr = tot = 0
    with torch.no_grad():
        for tokens, roles in va_ldr:
            tokens = tokens.to(DEVICE)
            roles = roles.to(DEVICE)
            try:
                res = model(tokens, role_labels=roles)
                pred = res["logits"][:, :-1, :].argmax(-1)
                tgt = tokens[:, 1:]
                mask = tgt != 0
                corr += (pred == tgt).masked_select(mask).sum().item()
                tot += mask.sum().item()
            except Exception:
                continue
    accuracy = corr / max(tot, 1)

    results = {
        "ppl": round(ppl, 4),
        "accuracy": round(accuracy, 4),
        "role_accuracy": round(role_acc, 4) if not math.isnan(role_acc) else "N/A",
        "throughput_tps": round(tps, 1),
        "latency_ms": round(lat_ms, 3),
        "params": n_params,
    }

    # ── print summary ──────────────────────────────────────────────────────────
    print(f"\n{'─'*55}")
    print(f"  Validation Perplexity  : {results['ppl']}")
    print(f"  Next-token Accuracy    : {results['accuracy']:.4f}")
    print(f"  Role Classification Acc: {results['role_accuracy']}")
    print(f"  Throughput             : {results['throughput_tps']} tok/s")
    print(f"  Latency (batch=16)     : {results['latency_ms']} ms")
    print(f"  Trainable Parameters   : {n_params:,}")
    print(f"{'─'*55}")

    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="VelocityMamba evaluation script")
    p.add_argument("--config", default="configs/default.yaml",
                   help="YAML config matching the checkpoint's architecture")
    p.add_argument("--checkpoint", default=None,
                   help="Path to .pt checkpoint file")
    p.add_argument("--model", default="velocity_mamba",
                   choices=list(MODEL_REGISTRY.keys()),
                   help="Which model architecture to evaluate")
    p.add_argument("--seed", type=int, default=42,
                   help="Seed used for the data split")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--seq_len", type=int, default=64)
    return p.parse_args()


# make Optional available at module level for the type hint above
from typing import Optional

if __name__ == "__main__":
    args = parse_args()
    evaluate(
        config_path=args.config,
        checkpoint=args.checkpoint,
        model_key=args.model,
        seed=args.seed,
        batch=args.batch,
        seq_len=args.seq_len,
    )
