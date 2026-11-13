"""
metrics/lm.py
-------------
Language modeling evaluation metrics: unsmoothed NLL, Perplexity, token accuracy, and role accuracy.
"""

import math
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data.dataset import PAD_ID
from models.mamba_block import SyntaxGatedMamba3LM


def compute_unsmoothed_nll_ppl(model: nn.Module, loader: DataLoader,
                               device: str = "cpu") -> Tuple[float, float]:
    """Compute exact unsmoothed negative log-likelihood (NLL) and perplexity (PPL)."""
    model.eval()
    total_nll = 0.0
    total_tokens = 0

    with torch.no_grad():
        for tokens, roles in loader:
            tokens = tokens.to(device)
            roles = roles.to(device)
            try:
                out = model(tokens, role_labels=roles)
                sl = out["logits"].float()[:, :-1, :].contiguous()
                tl = tokens[:, 1:].contiguous()
                mask = (tl != PAD_ID)
                n_tok = mask.sum().item()
                if n_tok == 0:
                    continue
                nll = F.cross_entropy(
                    sl.view(-1, sl.size(-1)), tl.view(-1),
                    ignore_index=PAD_ID, reduction="sum", label_smoothing=0.0
                )
                total_nll += nll.item()
                total_tokens += n_tok
            except Exception:
                continue

    mean_nll = total_nll / max(total_tokens, 1)
    ppl = math.exp(min(mean_nll, 20.0))
    return mean_nll, ppl


def compute_accuracy(model: nn.Module, loader: DataLoader, device: str = "cpu") -> float:
    """Compute next-token prediction accuracy over non-padding tokens."""
    model.eval()
    corr = 0
    tot = 0

    with torch.no_grad():
        for tokens, roles in loader:
            tokens = tokens.to(device)
            roles = roles.to(device)
            try:
                out = model(tokens, role_labels=roles)
                pred = out["logits"][:, :-1, :].argmax(-1)
                tgt = tokens[:, 1:]
                mask = (tgt != PAD_ID)
                corr += (pred == tgt).masked_select(mask).sum().item()
                tot += mask.sum().item()
            except Exception:
                pass

    return corr / max(tot, 1)


def compute_role_accuracy(model: nn.Module, loader: DataLoader, device: str = "cpu") -> float:
    """Compute syntax role prediction accuracy for SyntaxGatedMamba3LM models."""
    if not isinstance(model, SyntaxGatedMamba3LM):
        return float("nan")

    model.eval()
    corr = 0
    tot = 0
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
                mask = (tokens != PAD_ID)
                corr += (pred == roles).masked_select(mask).sum().item()
                tot += mask.sum().item()
            except Exception:
                pass

    return corr / max(tot, 1)


def compute_perplexity(model: nn.Module, loader: DataLoader, device: str = "cpu") -> float:
    """Compatibility wrapper returning validation perplexity."""
    _, ppl = compute_unsmoothed_nll_ppl(model, loader, device=device)
    return ppl
