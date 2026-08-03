import torch
import torch.nn as nn
import torch.nn.functional as F
from data.mbpp import SyntaxRoleVocab

class GateHead_SDG_v2(nn.Module):
    """FullSDG with velocity signal"""
    def __init__(self, d_model, nheads, num_roles, gate_strength, role_dim=64, **kw):
        super().__init__()
        self.role_dim = role_dim
        self.nheads = nheads
        self.ema_alpha = 0.3
        h = max(64, d_model // 2)
        self.role_mlp = nn.Sequential(
            nn.Linear(d_model, h), nn.GELU(), nn.LayerNorm(h), nn.Linear(h, num_roles)
        )
        self.role_emb = nn.Embedding(num_roles, role_dim)
        nn.init.orthogonal_(self.role_emb.weight)
        gate_in = d_model + role_dim + role_dim
        self.gate_proj = nn.Sequential(
            nn.Linear(gate_in, max(64, gate_in // 2)), nn.SiLU(),
            nn.LayerNorm(max(64, gate_in // 2)), nn.Linear(max(64, gate_in // 2), nheads)
        )
        self.syntax_res_proj = nn.Linear(role_dim, d_model, bias=False)
        self.syntax_res_norm = nn.LayerNorm(d_model)
        self.gate_strength = nn.Parameter(gate_strength.clone())

    def _soft_emb(self, h):
        logits = self.role_mlp(h.float()).clamp(-20., 20.)
        probs = torch.softmax(logits, -1)
        wp = probs * F.softplus(self.gate_strength)
        wp = wp / wp.sum(-1, keepdim=True).clamp(min=1e-6)
        return logits, wp @ self.role_emb.weight.float(), probs

    def forward(self, h, role_labels=None):
        B, L, _ = h.shape
        logits, e_t, _ = self._soft_emb(h)
        ema_prev = torch.zeros(B, 1, self.role_dim, device=h.device, dtype=torch.float32)
        delta_list = []
        for t in range(L):
            et = e_t[:, t:t + 1, :]
            delta_list.append(et - ema_prev.detach())
            ema_prev = (self.ema_alpha * et + (1 - self.ema_alpha) * ema_prev).detach()
        delta = torch.cat(delta_list, dim=1)
        gate_vec = torch.sigmoid(
            self.gate_proj(torch.cat([h.float(), e_t, delta], dim=-1)).clamp(-10., 10.)
        )
        r_syntax = self.syntax_res_norm(self.syntax_res_proj(e_t).to(h.dtype))
        return gate_vec.to(h.dtype), r_syntax, logits

class _SimpleGate(nn.Module):
    def __init__(self, d_model, nheads, num_roles, gate_strength, **kw):
        super().__init__()
        h = max(32, d_model // 4)
        self.mlp = nn.Sequential(nn.Linear(d_model, h), nn.ReLU(), nn.Linear(h, num_roles))
        self.head_scale = nn.Parameter(torch.ones(nheads))
        self.head_bias = nn.Parameter(torch.zeros(nheads))
        self._register_gs(gate_strength, nheads)

    def _register_gs(self, gs, nheads):
        self.register_buffer("gate_strength", torch.ones(SyntaxRoleVocab.NUM_ROLES))

    def _gs_val(self):
        return self.gate_strength

    def forward(self, h, role_labels=None):
        logits = self.mlp(h.float()).clamp(-20., 20.)
        probs = torch.softmax(logits, -1)
        gs = (probs * self._gs_val()).sum(-1, keepdim=True)
        g = torch.sigmoid((gs * self.head_scale + self.head_bias).clamp(-10., 10.)).to(h.dtype)
        return g, torch.zeros_like(h), logits

class GateHead_Uniform(_SimpleGate):
    pass

class GateHead_Fixed(_SimpleGate):
    def _register_gs(self, gs, nheads):
        self.register_buffer("gate_strength", gs.clone())

class GateHead_Static(_SimpleGate):
    def _register_gs(self, gs, nheads):
        self.gate_strength = nn.Parameter(gs.clone())
    def _gs_val(self):
        return F.softplus(self.gate_strength)

class GateHead_NoGate(nn.Module):
    def __init__(self, d_model, nheads, num_roles, gate_strength, **kw):
        super().__init__()
        self.nheads = nheads
    def forward(self, h, role_labels=None):
        B, L, _ = h.shape
        return (torch.ones(B, L, self.nheads, device=h.device, dtype=h.dtype),
                torch.zeros_like(h), None)

class GateHead_ShuffledRoles(GateHead_SDG_v2):
    """Negative control: role labels are randomly shuffled at every forward pass.
    Identical architecture to FullSDG but role signal is noise, proving that
    any gain in V6 comes from *correct* role information.
    """
    def forward(self, h, role_labels=None):
        B, L, _ = h.shape
        logits, e_t, _ = self._soft_emb(h)
        # shuffle along the sequence dimension (per-batch-item)
        idx = torch.stack([torch.randperm(L, device=h.device) for _ in range(B)], dim=0)
        e_t_shuffled = e_t[torch.arange(B, device=h.device).unsqueeze(1), idx]
        ema_prev = torch.zeros(B, 1, self.role_dim, device=h.device, dtype=torch.float32)
        delta_list = []
        for t in range(L):
            et = e_t_shuffled[:, t:t + 1, :]
            delta_list.append(et - ema_prev.detach())
            ema_prev = (self.ema_alpha * et + (1 - self.ema_alpha) * ema_prev).detach()
        delta = torch.cat(delta_list, dim=1)
        gate_vec = torch.sigmoid(
            self.gate_proj(
                torch.cat([h.float(), e_t_shuffled, delta], dim=-1)
            ).clamp(-10., 10.)
        )
        r_syntax = self.syntax_res_norm(self.syntax_res_proj(e_t_shuffled).to(h.dtype))
        return gate_vec.to(h.dtype), r_syntax, logits

GATE_REGISTRY = {
    "none": GateHead_NoGate,
    "uniform": GateHead_Uniform,
    "fixed": GateHead_Fixed,
    "static": GateHead_Static,
    "sdg": GateHead_SDG_v2,
    "shuffled": GateHead_ShuffledRoles,
}
