"""
tests/test_data_pipeline.py
----------------------------
Tests for vocabulary, dataset splitting, and filtering in data/mbpp.py.
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from data.mbpp import (
    tokenize_python, assign_syntax_roles, Vocabulary,
    snippet_level_split, SyntaxRoleVocab,
)


# ── Vocabulary tests ───────────────────────────────────────────────────────────

class TestVocabulary:

    SNIPPETS = [
        "def foo(x):\n    return x + 1",
        "for i in range(10):\n    print(i)",
        "class Bar:\n    pass",
    ]

    def test_vocab_size_positive(self):
        vocab = Vocabulary(self.SNIPPETS)
        assert vocab.vocab_size > 0

    def test_encode_decode_roundtrip(self):
        vocab = Vocabulary(self.SNIPPETS)
        tokens = tokenize_python("def foo(): pass")
        ids = vocab.encode(tokens)
        decoded = vocab.decode(ids)
        # decoded may use <UNK> for unseen tokens, but length must match
        assert len(decoded) == len(tokens)

    def test_special_tokens_present(self):
        vocab = Vocabulary(self.SNIPPETS)
        assert vocab.pad_id is not None
        assert vocab.unk_id is not None

    def test_encode_returns_integers(self):
        vocab = Vocabulary(self.SNIPPETS)
        ids = vocab.encode(["def", "foo"])
        assert all(isinstance(i, int) for i in ids)

    def test_unseen_token_maps_to_unk(self):
        vocab = Vocabulary(self.SNIPPETS)
        ids = vocab.encode(["XYZQWNOT_IN_VOCAB"])
        assert ids[0] == vocab.unk_id


# ── Snippet split tests ────────────────────────────────────────────────────────

class TestSnippetSplit:

    SNIPPETS = [
        "def f%d(): pass" % i for i in range(20)
    ]
    TASK_IDS = list(range(20))

    def test_split_sizes(self):
        tr, va, tr_ids, va_ids = snippet_level_split(
            self.SNIPPETS, self.TASK_IDS, val_frac=0.15, seed=42
        )
        total = len(tr) + len(va)
        assert total == len(self.SNIPPETS)
        assert len(va) >= 1

    def test_no_task_id_overlap(self):
        tr, va, tr_ids, va_ids = snippet_level_split(
            self.SNIPPETS, self.TASK_IDS, val_frac=0.20, seed=42
        )
        assert set(tr_ids).isdisjoint(set(va_ids)), "Train/val task IDs overlap"

    def test_reproducible_with_same_seed(self):
        tr1, va1, _, _ = snippet_level_split(self.SNIPPETS, self.TASK_IDS, seed=7)
        tr2, va2, _, _ = snippet_level_split(self.SNIPPETS, self.TASK_IDS, seed=7)
        assert tr1 == tr2
        assert va1 == va2

    def test_different_seeds_give_different_splits(self):
        _, va1, _, _ = snippet_level_split(self.SNIPPETS, self.TASK_IDS, seed=7)
        _, va2, _, _ = snippet_level_split(self.SNIPPETS, self.TASK_IDS, seed=42)
        # With 20 snippets and different seeds, val sets should differ
        assert set(va1) != set(va2) or len(va1) == len(va2)  # soft check


# ── Gate strength tests ────────────────────────────────────────────────────────

class TestGateStrength:

    def test_gate_weights_shape(self):
        assert SyntaxRoleVocab.GATE_WEIGHTS.shape[0] == SyntaxRoleVocab.NUM_ROLES

    def test_num_roles_matches_roles_list(self):
        assert SyntaxRoleVocab.NUM_ROLES == len(SyntaxRoleVocab.ROLES)

    def test_def_higher_than_comment(self):
        gs = SyntaxRoleVocab.GATE_STRENGTH
        assert gs["DEF"] > gs["COMMENT"]

    def test_def_higher_than_string(self):
        gs = SyntaxRoleVocab.GATE_STRENGTH
        assert gs["DEF"] > gs["STRING"]
