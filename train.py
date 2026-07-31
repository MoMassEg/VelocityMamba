import os
import sys
import time
import math
import random
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from copy import deepcopy

from data.mbpp import load_all_mbpp_snippets, Vocabulary, assign_syntax_roles, tokenize_python, snippet_level_split
from models.mamba_block import SyntaxGatedMamba3LM

def set_seed(s):
    torch.manual_seed(s)
    random.seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

class PythonCodeDataset(Dataset):
    def __init__(self, snippets, vocab, seq_len=64, augment=True, seed=42):
        rng = random.Random(seed)
        self.samples = []
        all_tokens, all_roles = [], []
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
    def _pad(t, r, seq_len, vocab):
        pad = seq_len - len(t)
        t = t[:seq_len] + [vocab.tok2id[vocab.PAD]] * max(pad, 0)
        r = r[:seq_len] + [0] * max(pad, 0)
        return t, r

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        t, r = self.samples[idx]
        return torch.tensor(t, dtype=torch.long), torch.tensor(r, dtype=torch.long)

def train(config_path, seed=42, output_dir="./results"):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    snippets, task_ids = load_all_mbpp_snippets()
    vocab = Vocabulary(snippets)

    tr_snips, va_snips, _, _ = snippet_level_split(snippets, task_ids, val_frac=0.15, seed=seed)
    tr_ds = PythonCodeDataset(tr_snips, vocab, seq_len=64, augment=True, seed=seed)
    va_ds = PythonCodeDataset(va_snips, vocab, seq_len=64, augment=False, seed=seed)

    tr_ldr = DataLoader(tr_ds, batch_size=32, shuffle=True)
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

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("base_lr", 3e-4))

    best_ppl = float("inf")
    os.makedirs(output_dir, exist_ok=True)

    for epoch in range(1, cfg.get("epochs", 20) + 1):
        model.train()
        for tokens, roles in tr_ldr:
            tokens, roles = tokens.to(device), roles.to(device)
            opt.zero_grad()
            res = model(tokens, role_labels=roles)
            loss = res["total_loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.get("grad_clip", 1.0))
            opt.step()

        model.eval()
        val_lm = 0.
        with torch.no_grad():
            for tokens, roles in va_ldr:
                tokens, roles = tokens.to(device), roles.to(device)
                res = model(tokens, role_labels=roles)
                val_lm += res["lm_loss"].item()
        val_ppl = math.exp(min(val_lm / max(len(va_ldr), 1), 20))
        print(f"Epoch {epoch}: Val PPL = {val_ppl:.2f}")

        if val_ppl < best_ppl:
            best_ppl = val_ppl
            torch.save(model.state_dict(), os.path.join(output_dir, "best_model.pt"))

if __name__ == "__main__":
    config_file = sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml"
    train(config_file)
