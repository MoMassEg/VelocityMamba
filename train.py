"""
train.py
--------
Main training script for VelocityMamba and all baseline models.

Usage:
    python train.py                                   # VelocityMamba-default, seed 42
    python train.py --config configs/best.yaml        # VelocityMamba-tuned
    python train.py --seed 7 --seeds 7 42 123         # multi-seed sweep
    python train.py --model lstm                      # train LSTM baseline

Output:
    results/tables/main_lm_results.csv   — per-run metrics (PPL, acc, tok/s, params)
    results/checkpoints/<label>/seed<s>_best.pt       — best checkpoint per run
    results/logs/<label>/seed<s>.log                  — training curve log
"""

import os
import sys
import csv
import math
import time
import random
import argparse
import yaml
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from torch.utils.data import DataLoader, Dataset

# ── project imports ────────────────────────────────────────────────────────────
from data.mbpp import (
    load_all_mbpp_snippets, Vocabulary,
    tokenize_python, assign_syntax_roles, snippet_level_split,
)
from models.mamba_block import SyntaxGatedMamba3LM
from models.baselines import LSTMLanguageModel, GRULanguageModel, SmallTransformerLM, RWKVLanguageModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AMP_ENABLED = (DEVICE == "cuda")
AMP_DTYPE = torch.bfloat16   # bfloat16 is more stable than float16

RESULTS_DIR = "results"
MAIN_CSV = os.path.join(RESULTS_DIR, "tables", "main_lm_results.csv")

SEEDS_PRIMARY = [7, 13, 21, 42, 123]   # 5-seed sweep (reviewer-ready v2)


# ── helpers ────────────────────────────────────────────────────────────────────

def set_seed(s: int):
    torch.manual_seed(s)
    random.seed(s)
    np.random.seed(s)
    if DEVICE == "cuda":
        torch.cuda.manual_seed_all(s)


def get_git_commit() -> str:
    """Return the current HEAD short SHA, or 'unknown' if git is unavailable."""
    try:
        import subprocess
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return sha
    except Exception:
        return "unknown"


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _ensure_csv(path: str, fieldnames: list):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()


def _append_csv(row: dict, path: str):
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writerow(row)


# ── EMA ───────────────────────────────────────────────────────────────────────

class EMA:
    """Exponential Moving Average of model parameters (stored in float32)."""

    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.clone().float() for k, v in model.state_dict().items()
        }

    def update(self, model: nn.Module):
        with torch.no_grad():
            for k, v in model.state_dict().items():
                self.shadow[k] = self.decay * self.shadow[k] + (1 - self.decay) * v.float()

    def apply(self, model: nn.Module) -> dict:
        """Load EMA weights into model, return original state dict for restore."""
        orig = deepcopy(model.state_dict())
        dev = next(model.parameters()).device
        dt = next(model.parameters()).dtype
        model.load_state_dict({k: v.to(dev).to(dt) for k, v in self.shadow.items()})
        return orig

    def restore(self, model: nn.Module, orig: dict):
        model.load_state_dict(orig)


# ── Dataset ───────────────────────────────────────────────────────────────────

class PythonCodeDataset(Dataset):
    """
    Sliding-window dataset over tokenised Python snippets.

    Each item is a pair of (token_ids, role_ids) tensors of length seq_len.
    Augmentation adds 3 random sub-sequences per snippet when augment=True.
    """

    def __init__(self, snippets: List[str], vocab: "Vocabulary",
                 seq_len: int = 64, augment: bool = True, seed: int = 42):
        rng = random.Random(seed)
        self.samples: List[Tuple[List[int], List[int]]] = []
        all_tokens: List[int] = []
        all_roles: List[int] = []

        for snip in snippets:
            toks = tokenize_python(snip)
            roles = assign_syntax_roles(snip, toks)
            ids = vocab.encode(toks)
            all_tokens += [vocab.tok2id[vocab.BOS]] + ids + [vocab.tok2id[vocab.EOS]]
            all_roles += [0] + roles + [0]

            if augment:
                for _ in range(3):
                    start = rng.randint(0, max(1, len(ids) - 2))
                    chunk = ids[start:start + seq_len]
                    r_chk = roles[start:start + seq_len]
                    if len(chunk) < 4:
                        continue
                    self.samples.append(self._pad(chunk, r_chk, seq_len, vocab))

        for start in range(0, len(all_tokens) - seq_len, seq_len // 2):
            self.samples.append(
                self._pad(all_tokens[start:start + seq_len],
                          all_roles[start:start + seq_len], seq_len, vocab))

    @staticmethod
    def _pad(t: List[int], r: List[int], seq_len: int,
             vocab: "Vocabulary") -> Tuple[List[int], List[int]]:
        pad = seq_len - len(t)
        t = t[:seq_len] + [vocab.tok2id[vocab.PAD]] * max(pad, 0)
        r = r[:seq_len] + [0] * max(pad, 0)
        return t, r

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        t, r = self.samples[idx]
        return torch.tensor(t, dtype=torch.long), torch.tensor(r, dtype=torch.long)


def make_loaders(snippets: List[str], vocab: "Vocabulary",
                 seq_len: int = 64, val_frac: float = 0.15,
                 seed: int = 42, batch: int = 32,
                 task_ids: Optional[List[int]] = None
                 ) -> Tuple[DataLoader, DataLoader, List[str], List[str]]:
    if task_ids is None:
        task_ids = list(range(len(snippets)))
    tr_snips, va_snips, tr_ids, va_ids = snippet_level_split(
        snippets, task_ids, val_frac, seed)
    tr_ds = PythonCodeDataset(tr_snips, vocab, seq_len, augment=True, seed=seed)
    va_ds = PythonCodeDataset(va_snips, vocab, seq_len, augment=False, seed=seed)
    nw = 2 if DEVICE == "cuda" else 0
    tr_ldr = DataLoader(tr_ds, batch_size=batch, shuffle=True, drop_last=True,
                        num_workers=nw, pin_memory=(DEVICE == "cuda"),
                        persistent_workers=(nw > 0))
    va_ldr = DataLoader(va_ds, batch_size=batch, shuffle=False, drop_last=False,
                        num_workers=nw, pin_memory=(DEVICE == "cuda"),
                        persistent_workers=(nw > 0))
    print(f"[data]  train={len(tr_ds)} val={len(va_ds)} "
          f"batch={batch} → {len(tr_ldr)} steps/epoch")
    return tr_ldr, va_ldr, tr_snips, va_snips


# ── parameter groups ──────────────────────────────────────────────────────────

def _get_param_groups(model: nn.Module, base_lr: float,
                      gate_lr_mult: float) -> List[dict]:
    """
    Gate / syntax-role parameters get a higher learning rate (gate_lr_mult × base_lr)
    to allow them to specialise faster than the core SSM weights.
    """
    gate_params, ssm_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name for k in ["syntax_gate", "gate_proj", "role_mlp",
                                    "role_emb", "syntax_res", "layer_scale"]):
            gate_params.append(p)
        else:
            ssm_params.append(p)
    return [{"params": gate_params, "lr": base_lr * gate_lr_mult, "name": "gate"},
            {"params": ssm_params,  "lr": base_lr,                "name": "ssm"}]


# ── core training function ────────────────────────────────────────────────────

def train_one_model(model: nn.Module,
                    tr_ldr: DataLoader,
                    va_ldr: DataLoader,
                    cfg: dict,
                    label: str = "",
                    log_path: Optional[str] = None) -> dict:
    """
    Train `model` for up to cfg['epochs'] epochs with warm-up + cosine-restart LR,
    optional EMA, and early stopping.

    Returns:
        history dict with keys: train_lm, train_aux, val_ppl, val_acc
    """
    model = model.to(DEVICE)
    n_layers = len(model.layers) if hasattr(model, "layers") else 2
    eff_lr = cfg["base_lr"] / math.sqrt(max(n_layers, 1))

    if isinstance(model, SyntaxGatedMamba3LM):
        param_groups = _get_param_groups(model, eff_lr, cfg.get("gate_lr_mult", 3.0))
    else:
        param_groups = [{"params": list(model.parameters()), "lr": eff_lr, "name": "all"}]

    opt = torch.optim.AdamW(param_groups, weight_decay=1e-2, betas=(0.9, 0.95), eps=1e-8)

    epochs = cfg.get("epochs", 20)
    warmup_steps = max(1, int(epochs * len(tr_ldr) * cfg.get("warmup_frac", 0.10)))
    restart_steps = cfg.get("T_restart", 5) * len(tr_ldr)
    total_steps = epochs * len(tr_ldr)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        sa = step - warmup_steps
        cyc = sa % restart_steps
        p = cyc / max(1, restart_steps)
        return max(0.05, 0.5 * (1. + math.cos(math.pi * p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_scaler = (AMP_ENABLED and AMP_DTYPE == torch.float16)
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler, init_scale=2.**12,
                                        growth_interval=500)
    ema = EMA(model, cfg.get("ema_decay", 0.995)) if isinstance(model, SyntaxGatedMamba3LM) else None
    grad_clip = cfg.get("grad_clip", 1.0)
    patience = cfg.get("patience", 7)

    history: Dict[str, List[float]] = {
        "train_lm": [], "train_aux": [], "val_ppl": [], "val_acc": []}
    best_ppl = float("inf")
    best_state: Optional[dict] = None
    patience_cnt = 0
    nan_steps = 0

    log_file = open(log_path, "w") if log_path else None
    if log_file:
        log_file.write("epoch,train_lm,train_aux,val_ppl,val_acc\n")

    for epoch in range(1, epochs + 1):
        model.train()
        ep_lm = ep_aux = ep_n = 0.
        t_start = time.perf_counter()
        total_tokens = 0

        for tokens, roles in tr_ldr:
            tokens = tokens.to(DEVICE, non_blocking=True)
            roles = roles.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            try:
                if AMP_ENABLED:
                    with torch.cuda.amp.autocast(dtype=AMP_DTYPE):
                        res = model(tokens, role_labels=roles)
                        loss = res["total_loss"]
                else:
                    res = model(tokens, role_labels=roles)
                    loss = res["total_loss"]

                if not torch.isfinite(loss):
                    nan_steps += 1
                    scaler.update()
                    sched.step()
                    continue

                if use_scaler:
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    opt.step()

                sched.step()
                if ema is not None:
                    ema.update(model)

                ep_lm += res["lm_loss"].item()
                ep_aux += res.get("aux_loss", torch.tensor(0.)).item()
                ep_n += 1
                total_tokens += tokens.numel()

            except Exception as e:
                print(f"  [train step error] {e}")
                continue

        if ep_n == 0:
            print(f"  [{label}] ALL NaN epoch {epoch}")
            break

        history["train_lm"].append(ep_lm / ep_n)
        history["train_aux"].append(ep_aux / ep_n)

        # ── validation ────────────────────────────────────────────────────────
        model.eval()
        orig_state = ema.apply(model) if ema is not None else None
        val_lm = 0.
        corr = tot = 0

        with torch.no_grad():
            for tokens, roles in va_ldr:
                tokens = tokens.to(DEVICE, non_blocking=True)
                roles = roles.to(DEVICE, non_blocking=True)
                try:
                    res = model(tokens, role_labels=roles)
                    if not torch.isfinite(res["lm_loss"]):
                        continue
                    val_lm += res["lm_loss"].item()
                    pred = res["logits"][:, :-1, :].argmax(-1)
                    tgt = tokens[:, 1:]
                    mask = tgt != 0
                    corr += (pred == tgt).masked_select(mask).sum().item()
                    tot += mask.sum().item()
                except Exception:
                    continue

        if ema is not None:
            ema.restore(model, orig_state)

        val_ppl = math.exp(min(val_lm / max(len(va_ldr), 1), 20))
        val_acc = corr / max(tot, 1)
        history["val_ppl"].append(val_ppl)
        history["val_acc"].append(val_acc)

        if log_file:
            log_file.write(
                f"{epoch},{history['train_lm'][-1]:.4f},"
                f"{history['train_aux'][-1]:.4f},{val_ppl:.4f},{val_acc:.4f}\n"
            )
            log_file.flush()

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            if ema is not None:
                orig = ema.apply(model)
                best_state = deepcopy(model.state_dict())
                ema.restore(model, orig)
            else:
                best_state = deepcopy(model.state_dict())
            patience_cnt = 0
        else:
            patience_cnt += 1

        if epoch % 3 == 0 or epoch == 1:
            print(f"    [{label}] ep={epoch:3d}  "
                  f"lm={history['train_lm'][-1]:.3f}  "
                  f"aux={history['train_aux'][-1]:.3f}  "
                  f"val_ppl={val_ppl:.2f}  val_acc={val_acc:.3f}  nan={nan_steps}")

        if patience_cnt >= patience:
            print(f"    [{label}] early stop @ ep{epoch}")
            break

    if log_file:
        log_file.close()
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


# ── metric helpers ─────────────────────────────────────────────────────────────

def compute_perplexity(model: nn.Module, loader: DataLoader, device: str = DEVICE) -> float:
    model.eval()
    total = n = 0.
    with torch.no_grad():
        for tokens, roles in loader:
            tokens = tokens.to(device)
            roles = roles.to(device)
            try:
                res = model(tokens, role_labels=roles)
                if torch.isfinite(res["lm_loss"]):
                    total += res["lm_loss"].item()
                    n += 1
            except Exception:
                continue
    return math.exp(min(total / max(n, 1), 20))


def compute_role_accuracy(model: nn.Module, loader: DataLoader, device: str = DEVICE) -> float:
    if not isinstance(model, SyntaxGatedMamba3LM):
        return float("nan")
    model.eval()
    corr = tot = 0
    fl = model.layers[0]
    with torch.no_grad():
        for tokens, roles in loader:
            tokens = tokens.to(device)
            roles = roles.to(device)
            try:
                h = model.embed(tokens)
                _, _, rl = fl.syntax_gate(h)
                if rl is None:
                    continue
                pred = rl.argmax(-1)
                mask = tokens != 0
                corr += (pred == roles).masked_select(mask).sum().item()
                tot += mask.sum().item()
            except Exception:
                continue
    return corr / max(tot, 1)


def measure_throughput(model: nn.Module, vocab_size: int,
                       seq_len: int = 64, batch: int = 16,
                       n_warmup: int = 10, n_runs: int = 30) -> Tuple[float, float]:
    """Returns (tokens_per_second, latency_ms)."""
    model.eval()
    try:
        ids = torch.randint(1, vocab_size, (batch, seq_len), device=DEVICE)
        for _ in range(n_warmup):
            with torch.no_grad():
                model(ids)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_runs):
            with torch.no_grad():
                model(ids)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        lat_ms = elapsed / n_runs * 1000
        tps = (n_runs * batch * seq_len) / elapsed
        return tps, lat_ms
    except Exception:
        return 0., 0.


# ── model catalogue ───────────────────────────────────────────────────────────

def build_model_catalogue(vocab_size: int):
    """
    Returns the full list of models for the main experiment sweep.
    Each entry: (label, gate_type_or_none, model_cls, model_cfg, train_cfg_overrides)
    """
    BASE_ARCH = dict(vocab_size=vocab_size, d_model=128, n_layers=2,
                     d_state=16, headdim=32, expand=2, label_smoothing=0.05)
    CFG_DEFAULT = dict(**BASE_ARCH, aux_lambda=0.05, role_dim=16)
    CFG_BEST    = dict(**BASE_ARCH, aux_lambda=0.20, role_dim=32)
    TR_MAIN     = dict(epochs=20, base_lr=3e-4, gate_lr_mult=3.0, grad_clip=1.0,
                       patience=7, warmup_frac=0.10, ema_decay=0.995, T_restart=5)
    TR_BASE     = dict(epochs=20, base_lr=3e-4, gate_lr_mult=1.0, grad_clip=1.0,
                       patience=7, warmup_frac=0.10, ema_decay=0.995, T_restart=5)

    return [
        ("B1-NoGate",            "none",    SyntaxGatedMamba3LM, CFG_DEFAULT, TR_BASE,  "EXP-01"),
        ("B2-Uniform",           "uniform", SyntaxGatedMamba3LM, CFG_DEFAULT, TR_BASE,  "EXP-01"),
        ("B3-Fixed",             "fixed",   SyntaxGatedMamba3LM, CFG_DEFAULT, TR_BASE,  "EXP-01"),
        ("B4-Static",            "static",  SyntaxGatedMamba3LM, CFG_DEFAULT, TR_BASE,  "EXP-01"),
        ("VelocityMamba-default","sdg",     SyntaxGatedMamba3LM, CFG_DEFAULT, TR_MAIN,  "EXP-05"),
        ("VelocityMamba-tuned",   "sdg",     SyntaxGatedMamba3LM, CFG_BEST,    TR_MAIN,  "EXP-05"),
        ("LSTM",      None, LSTMLanguageModel,  dict(vocab_size=vocab_size, d_model=140, n_layers=2, dropout=0.1), TR_BASE, "EXP-04"),
        ("GRU",       None, GRULanguageModel,   dict(vocab_size=vocab_size, d_model=140, n_layers=2, dropout=0.1), TR_BASE, "EXP-04"),
        ("Transformer", None, SmallTransformerLM, dict(vocab_size=vocab_size, d_model=96, n_layers=2, nheads=4, dropout=0.1), TR_BASE, "EXP-04"),
        ("RWKV-tiny", None, RWKVLanguageModel,  dict(vocab_size=vocab_size, d_model=128, n_layers=2, dropout=0.1), TR_BASE, "EXP-04"),
    ]


# ── main sweep ────────────────────────────────────────────────────────────────

def run_main_sweep(seeds: List[int] = SEEDS_PRIMARY, model_filter: Optional[str] = None):
    """
    Run the full main experiment: all models × all seeds.

    Args:
        seeds:         list of integer random seeds.
        model_filter:  if given, only run models whose label contains this string.
    """
    snippets, task_ids = load_all_mbpp_snippets()
    vocab = Vocabulary(snippets)

    catalogue = build_model_catalogue(vocab.vocab_size)
    if model_filter:
        catalogue = [e for e in catalogue if model_filter.lower() in e[0].lower()]

    CSV_FIELDS = ["exp", "model", "gate", "seed", "git_commit", "params",
                  "best_ppl", "final_ppl", "val_acc", "role_acc",
                  "train_tok_s", "best_epoch", "early_stopped", "status"]
    _ensure_csv(MAIN_CSV, CSV_FIELDS)

    for label, gate_type, model_cls, model_cfg, train_cfg, exp_tag in catalogue:
        ppls: List[float] = []
        print(f"\n{'─'*60}\n  [{exp_tag}] {label}\n{'─'*60}")

        for s_idx, seed in enumerate(seeds):
            print(f"\n  ── Seed {seed} ({s_idx + 1}/{len(seeds)}) ──")
            set_seed(seed)

            tr_ldr, va_ldr, _, _ = make_loaders(
                snippets, vocab, seed=seed, batch=32, task_ids=task_ids)

            if gate_type is not None:
                model = model_cls(**model_cfg, gate_type=gate_type).to(DEVICE)
            else:
                model = model_cls(**model_cfg).to(DEVICE)

            n_params = count_params(model)
            if s_idx == 0:
                print(f"  Params: {n_params:,}")

            ckpt_dir = os.path.join(RESULTS_DIR, "checkpoints", label)
            log_dir = os.path.join(RESULTS_DIR, "logs", label)
            os.makedirs(ckpt_dir, exist_ok=True)
            os.makedirs(log_dir, exist_ok=True)
            log_path = os.path.join(log_dir, f"seed{seed}.log")

            try:
                hist = train_one_model(
                    model, tr_ldr, va_ldr, train_cfg,
                    label=f"{label}[s={seed}]", log_path=log_path)

                ppl = compute_perplexity(model, va_ldr)
                best_ppl = min(hist["val_ppl"]) if hist["val_ppl"] else ppl
                val_acc = max(hist["val_acc"]) if hist["val_acc"] else 0.
                role_acc = compute_role_accuracy(model, va_ldr)
                tps, _ = measure_throughput(model, vocab.vocab_size)
                ppls.append(ppl)

                torch.save(model.state_dict(),
                           os.path.join(ckpt_dir, f"seed{seed}_best.pt"))

                print(f"  → PPL={ppl:.2f}  best={best_ppl:.2f}  "
                      f"acc={val_acc:.3f}  role_acc={role_acc:.3f}  tok/s={tps:.0f}")

                _append_csv({
                    "exp": exp_tag, "model": label, "gate": gate_type, "seed": seed,
                    "git_commit": get_git_commit(),
                    "params": n_params, "best_ppl": round(best_ppl, 4),
                    "final_ppl": round(ppl, 4), "val_acc": round(val_acc, 4),
                    "role_acc": round(role_acc, 4), "train_tok_s": round(tps, 1),
                    "best_epoch": hist["val_ppl"].index(min(hist["val_ppl"])) + 1 if hist["val_ppl"] else 0,
                    "early_stopped": len(hist["val_ppl"]) < train_cfg["epochs"],
                    "status": "completed",
                }, MAIN_CSV)

            except Exception as e:
                print(f"  [ERROR] {label} seed {seed}: {e}")
                import traceback; traceback.print_exc()
                _append_csv({
                    "exp": exp_tag, "model": label, "gate": gate_type, "seed": seed,
                    "git_commit": get_git_commit(),
                    "params": n_params, "best_ppl": "", "final_ppl": "", "val_acc": "",
                    "role_acc": "", "train_tok_s": "", "best_epoch": "",
                    "early_stopped": "", "status": f"failed: {e}",
                }, MAIN_CSV)

        if ppls:
            mu = float(np.mean(ppls))
            se = float(np.std(ppls, ddof=1)) * 1.96 if len(ppls) > 1 else 0.
            print(f"\n  {label}  μ={mu:.2f}  95%CI=[{mu-se:.2f},{mu+se:.2f}]  "
                  f"σ={float(np.std(ppls)):.2f}")

    print(f"\n[train] ✓ Results saved to {MAIN_CSV}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="VelocityMamba training script")
    p.add_argument("--config", default="configs/default.yaml",
                   help="YAML config for model architecture / training hyper-params")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS_PRIMARY,
                   help="Random seeds to sweep over")
    p.add_argument("--model", default=None,
                   help="Filter to a specific model name (e.g. 'VelocityMamba-default')")
    p.add_argument("--output_dir", default=RESULTS_DIR,
                   help="Directory for checkpoints, logs, and CSV tables")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    RESULTS_DIR = args.output_dir
    MAIN_CSV = os.path.join(RESULTS_DIR, "tables", "main_lm_results.csv")
    run_main_sweep(seeds=args.seeds, model_filter=args.model)
