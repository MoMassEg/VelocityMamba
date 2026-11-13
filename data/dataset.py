"""
data/dataset.py
---------------
Dataset classes, caching, DataLoader constructors, and Joint Vocabulary tools.
"""

import random
from typing import List, Optional, Tuple
import torch
from torch.utils.data import Dataset, DataLoader

from data.mbpp import (
    Vocabulary, tokenize_python, assign_syntax_roles,
    snippet_level_split
)

PAD_ID = 0


class _TokenCache:
    """Pre-tokenized and role-labelled RAM cache to avoid redundant tokenization."""
    def __init__(self, snippets: List[str], vocab_obj: Vocabulary):
        self.all_ids = []
        self.all_roles = []
        bos_id = vocab_obj.bos_id
        eos_id = vocab_obj.eos_id
        for snip in snippets:
            toks = tokenize_python(snip)
            roles = assign_syntax_roles(snip, toks)
            ids = vocab_obj.encode(toks)
            self.all_ids.append([bos_id] + ids + [eos_id])
            self.all_roles.append([0] + roles + [0])


class PythonCodeDataset(Dataset):
    """
    Sequence-chunked and padded dataset for Python code language modeling.
    Supports in-memory caching and optional sequence augmentation.
    """
    def __init__(self, snippets: List[str], vocab_obj: Vocabulary, seq_len: int = 64,
                 augment: bool = True, seed: int = 42, cache: Optional[_TokenCache] = None,
                 base_snippets: Optional[List[str]] = None, stride: Optional[int] = None,
                 fast_mode: bool = False):
        rng = random.Random(seed)
        self.seq_len = seq_len
        self.samples = []
        per_snip = []

        base = base_snippets if base_snippets is not None else snippets
        snip_set = {id(s): i for i, s in enumerate(base)} if cache else {}

        bos_id = vocab_obj.bos_id
        eos_id = vocab_obj.eos_id

        for s in snippets:
            idx = snip_set.get(id(s)) if cache else None
            if idx is not None and idx < len(cache.all_ids):
                per_snip.append((cache.all_ids[idx], cache.all_roles[idx]))
            else:
                toks = tokenize_python(s)
                roles = assign_syntax_roles(s, toks)
                ids = vocab_obj.encode(toks)
                per_snip.append(([bos_id] + ids + [eos_id], [0] + roles + [0]))

        all_tokens = []
        all_roles_flat = []
        for ids, roles in per_snip:
            all_tokens.extend(ids)
            all_roles_flat.extend(roles)

        if augment and not fast_mode:
            for ids, roles in per_snip:
                core = ids[1:-1]
                rcore = roles[1:-1]
                for _ in range(2):
                    start = rng.randint(0, max(1, len(core) - 2))
                    chunk = core[start:start + seq_len]
                    rchk = rcore[start:start + seq_len]
                    if len(chunk) < 4:
                        continue
                    self.samples.append(self._pad_to_tensor(chunk, rchk, seq_len))

        if stride is None:
            is_small = (len(snippets) < 300)
            stride = 16 if is_small else (32 if fast_mode else 16)

        for start in range(0, max(0, len(all_tokens) - seq_len), stride):
            self.samples.append(
                self._pad_to_tensor(
                    all_tokens[start:start + seq_len],
                    all_roles_flat[start:start + seq_len],
                    seq_len
                )
            )

        if len(self.samples) == 0 and per_snip:
            for ids, roles in per_snip:
                self.samples.append(self._pad_to_tensor(ids, roles, seq_len))

    @staticmethod
    def _pad_to_tensor(t: List[int], r: List[int], seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        pad = seq_len - len(t)
        t_out = t[:seq_len] + [PAD_ID] * max(pad, 0)
        r_out = r[:seq_len] + [0] * max(pad, 0)
        return (torch.tensor(t_out, dtype=torch.long), torch.tensor(r_out, dtype=torch.long))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def build_joint_vocabulary(snippets_mbpp: List[str], snippets_he: List[str]) -> Vocabulary:
    """Build a unified joint vocabulary ensuring exact token ID alignment across datasets."""
    return Vocabulary(snippets_mbpp + snippets_he)


def make_loaders(snippets: List[str], vocab_obj: Vocabulary, seq_len: int = 64,
                 val_frac: float = 0.15, seed: int = 42, batch: int = 64,
                 task_ids: Optional[List] = None, cache: Optional[_TokenCache] = None,
                 dataset_name: str = "dataset", fast_mode: bool = False,
                 device: str = "cpu") -> Tuple[DataLoader, DataLoader, List[str], List[str]]:
    """Construct training and validation DataLoaders with stratified splits."""
    if task_ids is None:
        task_ids = list(range(len(snippets)))

    tr_snips, va_snips, tr_ids, va_ids = snippet_level_split(snippets, task_ids, val_frac, seed)

    is_small = (len(snippets) < 300)
    stride_tr = 16 if is_small else 32
    stride_va = 32 if is_small else 64
    batch_eff = 32 if is_small else 64

    tr_ds = PythonCodeDataset(
        tr_snips, vocab_obj, seq_len, augment=True, seed=seed,
        cache=cache, base_snippets=snippets, stride=stride_tr, fast_mode=fast_mode
    )
    va_ds = PythonCodeDataset(
        va_snips, vocab_obj, seq_len, augment=False, seed=seed,
        cache=cache, base_snippets=snippets, stride=stride_va, fast_mode=fast_mode
    )

    batch_tr = min(batch_eff, max(1, len(tr_ds)))
    batch_va = min(batch_eff, max(1, len(va_ds)))

    tr_ldr = DataLoader(
        tr_ds, batch_size=batch_tr, shuffle=True,
        drop_last=(len(tr_ds) > batch_tr),
        pin_memory=(device == "cuda")
    )
    va_ldr = DataLoader(
        va_ds, batch_size=batch_va, shuffle=False, drop_last=False,
        pin_memory=(device == "cuda")
    )

    return tr_ldr, va_ldr, tr_snips, va_snips
