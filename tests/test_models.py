"""
tests/test_models.py
---------------------
Smoke-tests for model forward passes and gate heads.
Tests run CPU-only (no GPU required) with tiny dimensions.
"""

import pytest
import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Gate head tests ────────────────────────────────────────────────────────────

class TestGateHeads:
    D = 16
    NHEADS = 2
    NUM_ROLES = 9
    B, L = 2, 8
    GATE_STRENGTH = torch.ones(9)

    def _make_hidden(self):
        return torch.randn(self.B, self.L, self.D)

    def test_no_gate_output_shape(self):
        from models.gates import GateHead_NoGate
        gate = GateHead_NoGate(self.D, self.NHEADS, self.NUM_ROLES, self.GATE_STRENGTH)
        h = self._make_hidden()
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)
        assert r.shape == h.shape
        assert logits is None

    def test_no_gate_is_all_ones(self):
        from models.gates import GateHead_NoGate
        gate = GateHead_NoGate(self.D, self.NHEADS, self.NUM_ROLES, self.GATE_STRENGTH)
        h = self._make_hidden()
        g, _, _ = gate(h)
        assert torch.allclose(g, torch.ones_like(g))

    def test_sdg_output_shapes(self):
        from models.gates import GateHead_SDG_v2
        gate = GateHead_SDG_v2(self.D, self.NHEADS, self.NUM_ROLES,
                                self.GATE_STRENGTH, role_dim=4)
        h = self._make_hidden()
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)
        assert r.shape == h.shape
        assert logits.shape == (self.B, self.L, self.NUM_ROLES)

    def test_sdg_gate_in_01(self):
        from models.gates import GateHead_SDG_v2
        gate = GateHead_SDG_v2(self.D, self.NHEADS, self.NUM_ROLES,
                                self.GATE_STRENGTH, role_dim=4)
        h = self._make_hidden()
        g, _, _ = gate(h)
        assert g.min() >= 0.0
        assert g.max() <= 1.0

    def test_shuffled_gate_output_shapes(self):
        from models.gates import GateHead_ShuffledRoles
        gate = GateHead_ShuffledRoles(self.D, self.NHEADS, self.NUM_ROLES,
                                       self.GATE_STRENGTH, role_dim=4)
        h = self._make_hidden()
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)
        assert r.shape == h.shape

    def test_static_gate_output_shapes(self):
        from models.gates import GateHead_Static
        gate = GateHead_Static(self.D, self.NHEADS, self.NUM_ROLES, self.GATE_STRENGTH)
        h = self._make_hidden()
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)

    def test_uniform_gate_output_shapes(self):
        from models.gates import GateHead_Uniform
        gate = GateHead_Uniform(self.D, self.NHEADS, self.NUM_ROLES, self.GATE_STRENGTH)
        h = self._make_hidden()
        g, r, logits = gate(h)
        assert g.shape == (self.B, self.L, self.NHEADS)


# ── Full model smoke tests ─────────────────────────────────────────────────────

class TestSyntaxGatedMamba3LM:
    VOCAB_SIZE = 50
    D_MODEL = 16
    N_LAYERS = 1
    D_STATE = 4
    HEADDIM = 4
    B, L = 2, 8

    def _make_model(self, gate_type="sdg"):
        from models.mamba_block import SyntaxGatedMamba3LM
        return SyntaxGatedMamba3LM(
            vocab_size=self.VOCAB_SIZE,
            d_model=self.D_MODEL,
            n_layers=self.N_LAYERS,
            d_state=self.D_STATE,
            headdim=self.HEADDIM,
            expand=2,
            gate_type=gate_type,
            aux_lambda=0.05,
            role_dim=4,
            label_smoothing=0.0,
        )

    def test_forward_returns_logits(self):
        model = self._make_model("sdg")
        x = torch.randint(0, self.VOCAB_SIZE, (self.B, self.L))
        roles = torch.zeros(self.B, self.L, dtype=torch.long)
        logits, loss = model(x, roles)
        assert logits.shape == (self.B, self.L, self.VOCAB_SIZE)

    def test_forward_no_gate(self):
        model = self._make_model("none")
        x = torch.randint(0, self.VOCAB_SIZE, (self.B, self.L))
        roles = torch.zeros(self.B, self.L, dtype=torch.long)
        logits, loss = model(x, roles)
        assert logits.shape == (self.B, self.L, self.VOCAB_SIZE)

    def test_loss_is_scalar(self):
        model = self._make_model("sdg")
        x = torch.randint(0, self.VOCAB_SIZE, (self.B, self.L))
        roles = torch.zeros(self.B, self.L, dtype=torch.long)
        _, loss = model(x, roles)
        assert loss.dim() == 0

    def test_loss_is_positive(self):
        model = self._make_model("sdg")
        x = torch.randint(0, self.VOCAB_SIZE, (self.B, self.L))
        roles = torch.zeros(self.B, self.L, dtype=torch.long)
        _, loss = model(x, roles)
        assert loss.item() > 0

    def test_param_count_positive(self):
        model = self._make_model("sdg")
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n > 0

    def test_no_gate_fewer_params_than_sdg(self):
        from models.mamba_block import SyntaxGatedMamba3LM
        cfg = dict(vocab_size=self.VOCAB_SIZE, d_model=self.D_MODEL,
                   n_layers=self.N_LAYERS, d_state=self.D_STATE,
                   headdim=self.HEADDIM, expand=2, label_smoothing=0.0)
        m_nogate = SyntaxGatedMamba3LM(**cfg, gate_type="none", aux_lambda=0.0, role_dim=4)
        m_sdg    = SyntaxGatedMamba3LM(**cfg, gate_type="sdg",  aux_lambda=0.05, role_dim=4)
        n_nogate = sum(p.numel() for p in m_nogate.parameters())
        n_sdg    = sum(p.numel() for p in m_sdg.parameters())
        assert n_sdg > n_nogate, "SDG model should have more parameters than NoGate"


class TestBaselineModelsForward:
    """CPU smoke-tests for all baseline models: LSTM, GRU, Transformer, RWKV."""
    VOCAB_SIZE = 50
    B, L = 2, 8

    def _ids(self):
        return torch.randint(1, self.VOCAB_SIZE, (self.B, self.L))

    def test_lstm_forward_shape(self):
        from models.baselines import LSTMLanguageModel
        model = LSTMLanguageModel(self.VOCAB_SIZE, d_model=16, n_layers=2, dropout=0.0)
        out = model(self._ids(), role_labels=torch.zeros(self.B, self.L, dtype=torch.long))
        assert out["logits"].shape == (self.B, self.L, self.VOCAB_SIZE)
        assert "lm_loss" in out

    def test_gru_forward_shape(self):
        from models.baselines import GRULanguageModel
        model = GRULanguageModel(self.VOCAB_SIZE, d_model=16, n_layers=2, dropout=0.0)
        out = model(self._ids(), role_labels=torch.zeros(self.B, self.L, dtype=torch.long))
        assert out["logits"].shape == (self.B, self.L, self.VOCAB_SIZE)
        assert "lm_loss" in out

    def test_transformer_forward_shape(self):
        from models.baselines import SmallTransformerLM
        model = SmallTransformerLM(self.VOCAB_SIZE, d_model=16, n_layers=2, nheads=2, dropout=0.0)
        out = model(self._ids(), role_labels=torch.zeros(self.B, self.L, dtype=torch.long))
        assert out["logits"].shape == (self.B, self.L, self.VOCAB_SIZE)
        assert "lm_loss" in out

    def test_rwkv_forward_shape(self):
        from models.baselines import RWKVLanguageModel
        model = RWKVLanguageModel(self.VOCAB_SIZE, d_model=16, n_layers=2, dropout=0.0)
        out = model(self._ids(), role_labels=torch.zeros(self.B, self.L, dtype=torch.long))
        assert out["logits"].shape == (self.B, self.L, self.VOCAB_SIZE)
        assert "lm_loss" in out

    def test_rwkv_loss_is_positive(self):
        from models.baselines import RWKVLanguageModel
        model = RWKVLanguageModel(self.VOCAB_SIZE, d_model=16, n_layers=2, dropout=0.0)
        out = model(self._ids(), role_labels=torch.zeros(self.B, self.L, dtype=torch.long))
        assert out["lm_loss"].item() > 0.0

    def test_rwkv_param_count(self):
        from models.baselines import RWKVLanguageModel
        model = RWKVLanguageModel(self.VOCAB_SIZE, d_model=16, n_layers=2)
        n = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n > 0
