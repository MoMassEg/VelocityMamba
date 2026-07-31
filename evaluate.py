import os
import sys
import math
import yaml
import torch
from torch.utils.data import DataLoader

from data.mbpp import load_all_mbpp_snippets, Vocabulary, snippet_level_split
from train import PythonCodeDataset
from models.mamba_block import SyntaxGatedMamba3LM

def evaluate(config_path, model_checkpoint, seed=42):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    snippets, task_ids = load_all_mbpp_snippets()
    vocab = Vocabulary(snippets)

    _, va_snips, _, _ = snippet_level_split(snippets, task_ids, val_frac=0.15, seed=seed)
    va_ds = PythonCodeDataset(va_snips, vocab, seq_len=64, augment=False, seed=seed)
    va_ldr = DataLoader(va_ds, batch_size=32, shuffle=False)

    model = SyntaxGatedMamba3LM(
        vocab_size=vocab.vocab_size,
        d_model=cfg.get("d_model", 128),
        n_layers=cfg.get("n_layers", 2),
        d_state=cfg.get("d_state", 16),
        headdim=cfg.get("headdim", 32),
        expand=cfg.get("expand", 2),
        gate_type="sdg",
        aux_lambda=cfg.get("aux_lambda", 0.05),
        role_dim=cfg.get("role_dim", 16),
        label_smoothing=cfg.get("label_smoothing", 0.05)
    ).to(device)

    if os.path.exists(model_checkpoint):
        model.load_state_dict(torch.load(model_checkpoint, map_location=device))

    model.eval()
    val_lm = 0.
    with torch.no_grad():
        for tokens, roles in va_ldr:
            tokens, roles = tokens.to(device), roles.to(device)
            res = model(tokens, role_labels=roles)
            val_lm += res["lm_loss"].item()
    val_ppl = math.exp(min(val_lm / max(len(va_ldr), 1), 20))
    print(f"Evaluated Model PPL: {val_ppl:.2f}")
    return val_ppl

if __name__ == "__main__":
    cfg_p = sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml"
    ckpt_p = sys.argv[2] if len(sys.argv) > 2 else "results/best_model.pt"
    evaluate(cfg_p, ckpt_p)
