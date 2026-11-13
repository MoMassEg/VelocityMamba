"""
tests/test_generalization.py
----------------------------
Tests for new dataset-level generalization features:
HumanEval loading, joint vocabulary, content/velocity gate heads,
functional benchmark execution, and statistical tools.
"""

import pytest
import math
import torch
import torch.nn as nn

from data.humaneval import load_humaneval, _HUMANEVAL_FALLBACK_TASKS
from data.mbpp import load_mbpp, Vocabulary
from data.dataset import build_joint_vocabulary, _TokenCache, PythonCodeDataset, make_loaders
from models.gates import GateHead_ContentOnly, GateHead_VelocityOnly, GATE_REGISTRY
from models.baselines import MambaOfficialBaseline, RWKVSmallLM
from metrics.functional import _syntax_ok, _try_exec_python, evaluate_functional_benchmark
from metrics.statistics import ci95, full_stats, cohens_d, ttest_paired, ttest_welch


class TestHumanEvalPipeline:
    def test_humaneval_fallback_tasks_valid(self):
        assert len(_HUMANEVAL_FALLBACK_TASKS) >= 20
        task0 = _HUMANEVAL_FALLBACK_TASKS[0]
        assert "task_id" in task0
        assert "prompt" in task0
        assert "canonical_solution" in task0
        assert "tests" in task0
        assert len(task0["tests"]) > 0

    def test_load_humaneval(self):
        snippets, task_ids, tasks = load_humaneval()
        assert len(snippets) > 0
        assert len(snippets) == len(task_ids)
        assert len(tasks) > 0
        assert all(isinstance(s, str) and len(s) > 10 for s in snippets)

    def test_build_joint_vocabulary(self):
        mbpp_snips, _ = load_mbpp()
        he_snips, _, _ = load_humaneval()
        joint_vocab = build_joint_vocabulary(mbpp_snips, he_snips)
        assert joint_vocab.vocab_size > 0
        assert joint_vocab.pad_id == 0
        assert joint_vocab.bos_id == 1
        assert joint_vocab.eos_id == 2
        assert joint_vocab.unk_id == 3

    def test_token_cache(self):
        he_snips, _, _ = load_humaneval()
        vocab = Vocabulary(he_snips)
        cache = _TokenCache(he_snips[:5], vocab)
        assert len(cache.all_ids) == 5
        assert len(cache.all_roles) == 5
        assert cache.all_ids[0][0] == vocab.bos_id
        assert cache.all_ids[0][-1] == vocab.eos_id

    def test_dataset_with_cache(self):
        he_snips, _, _ = load_humaneval()
        vocab = Vocabulary(he_snips)
        cache = _TokenCache(he_snips, vocab)
        ds = PythonCodeDataset(he_snips, vocab, seq_len=32, cache=cache, base_snippets=he_snips)
        assert len(ds) > 0
        toks, roles = ds[0]
        assert toks.shape == (32,)
        assert roles.shape == (32,)


class TestNewGateHeads:
    D = 16
    NHEADS = 2
    NUM_ROLES = 9
    B, L = 2, 8
    GATE_STRENGTH = torch.ones(9)

    def test_content_only_gate(self):
        gate = GateHead_ContentOnly(self.D, self.NHEADS, self.NUM_ROLES, self.GATE_STRENGTH)
        h = torch.randn(self.B, self.L, self.D)
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)
        assert g.min() >= 0.0 and g.max() <= 1.0
        assert r.shape == h.shape
        assert logits is None

    def test_velocity_only_gate(self):
        gate = GateHead_VelocityOnly(self.D, self.NHEADS, self.NUM_ROLES, self.GATE_STRENGTH, role_dim=4)
        h = torch.randn(self.B, self.L, self.D)
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)
        assert g.min() >= 0.0 and g.max() <= 1.0
        assert r.shape == h.shape
        assert logits.shape == (self.B, self.L, self.NUM_ROLES)

    def test_gate_registry_contains_new_gates(self):
        assert "content_only" in GATE_REGISTRY
        assert "velocity_only" in GATE_REGISTRY


class TestNewBaselines:
    VOCAB_SIZE = 50
    B, L = 2, 8

    def test_mamba_official_baseline_forward(self):
        model = MambaOfficialBaseline(self.VOCAB_SIZE, d_model=16, n_layers=1, d_state=4, headdim=4)
        x = torch.randint(1, self.VOCAB_SIZE, (self.B, self.L))
        roles = torch.zeros(self.B, self.L, dtype=torch.long)
        out = model(x, roles)
        assert out["logits"].shape == (self.B, self.L, self.VOCAB_SIZE)
        assert "total_loss" in out
        assert out["total_loss"].item() > 0.0

    def test_rwkv_small_lm_forward(self):
        model = RWKVSmallLM(self.VOCAB_SIZE, d_model=16, n_layers=1)
        x = torch.randint(1, self.VOCAB_SIZE, (self.B, self.L))
        roles = torch.zeros(self.B, self.L, dtype=torch.long)
        out = model(x, roles)
        assert out["logits"].shape == (self.B, self.L, self.VOCAB_SIZE)
        assert "total_loss" in out
        assert out["total_loss"].item() > 0.0


class TestFunctionalAndStatistics:
    def test_syntax_ok(self):
        assert _syntax_ok("def f(x): return x + 1") is True
        assert _syntax_ok("def f(x) return x + 1") is False

    def test_try_exec_python(self):
        valid_code = "def add(a, b):\n    return a + b"
        pass_test = "assert add(1, 2) == 3"
        fail_test = "assert add(1, 2) == 4"

        res_pass = _try_exec_python(valid_code, pass_test, timeout=2.0)
        assert res_pass["passed"] is True

        res_fail = _try_exec_python(valid_code, fail_test, timeout=2.0)
        assert res_fail["passed"] is False
        assert res_fail["error_type"] == "assertion"

    def test_ci95_and_full_stats(self):
        vals = [10.0, 11.0, 10.5, 9.5, 10.2]
        m, ci = ci95(vals)
        assert math.isclose(m, sum(vals)/len(vals), abs_tol=1e-5)
        assert ci > 0.0

        stats = full_stats(vals)
        assert stats["mean"] == pytest.approx(m, 1e-4)
        assert stats["n"] == 5
        assert stats["best"] == 9.5
        assert stats["worst"] == 11.0

    def test_cohens_d_and_ttests(self):
        a = [10.0, 10.2, 9.8, 10.1, 9.9]
        b = [12.0, 12.3, 11.9, 12.1, 12.2]
        d = cohens_d(a, b)
        assert d < 0  # a has lower values than b
        pt, pp = ttest_paired(a, b)
        assert pp < 0.01  # highly significant difference
