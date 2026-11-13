import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from models.base import RMSNorm, BaseModel, ModelOutput
from models.gates import GATE_REGISTRY
from data.mbpp import SyntaxRoleVocab


def chunked_ssm_scan(x, K, Q, ADT, DT, gate, D, nheads, headdim, d_state):
    """
    SSM recurrence scan optimized with tensor broadcasting and clamping.
    """
    B, L = x.shape[0], x.shape[1]
    h_state = torch.zeros(B, nheads, headdim, d_state, device=x.device, dtype=torch.float32)
    y_buf = torch.zeros(B, L, nheads, headdim, device=x.device, dtype=torch.float32)

    for i in range(L):
        decay = torch.exp(ADT[:, i, :].clamp(-8.0, 0.0))[:, :, None, None]
        dt_i = DT[:, i, :].clamp(1e-4, 4.0)[:, :, None, None]
        kx_i = x[:, i].unsqueeze(-1) * K[:, i].unsqueeze(-2)
        h_new = decay * h_state + dt_i * kx_i
        if gate is not None:
            g = gate[:, i, :].clamp(0.0, 1.0)[:, :, None, None]
            h_state = g * h_new + (1.0 - g) * h_state
        else:
            h_state = h_new
        h_state = h_state.clamp(-1e3, 1e3)
        y_buf[:, i] = (
            (Q[:, i].unsqueeze(-2) * h_state).sum(dim=-1) + D[None, :, None] * x[:, i]
        ).clamp(-1e4, 1e4)

    return y_buf


class Mamba3SurrogateBlock(nn.Module):
    def __init__(self, d_model: int = 128, d_state: int = 16, expand: int = 2,
                 headdim: int = 32, ngroups: int = 1,
                 num_roles: int = SyntaxRoleVocab.NUM_ROLES,
                 gate_type: str = "sdg", A_floor: float = 0.01,
                 role_dim: int = 32, layer_scale_init: float = 0.1,
                 device=None, dtype=None):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = expand * d_model
        assert self.d_inner % headdim == 0
        self.nheads = self.d_inner // headdim
        self.headdim = headdim
        self.num_bc_heads = ngroups
        self.A_floor = A_floor
        self.gate_type = gate_type
        self.num_rope_angles = max(1, d_state // 4)
        fkw = {"device": device, "dtype": dtype}

        self.in_norm = RMSNorm(d_model)
        d_in_proj = (
            2 * self.d_inner + 2 * self.d_state * self.num_bc_heads
            + 3 * self.nheads + self.num_rope_angles
        )
        self.in_proj = nn.Linear(d_model, d_in_proj, bias=False, **fkw)
        _dt = torch.exp(
            torch.rand(self.nheads) * (math.log(0.05) - math.log(0.005)) + math.log(0.005)
        ).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(
            (_dt + torch.log(-torch.expm1(-_dt))).float().clamp(-3.0, 3.0)
        )
        self.dt_bias._no_weight_decay = True
        self.B_norm = RMSNorm(d_state)
        self.C_norm = RMSNorm(d_state)
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.D._no_weight_decay = True
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False, **fkw)
        self.layer_scale = nn.Parameter(torch.full((d_model,), layer_scale_init))

        gate_cls = GATE_REGISTRY[gate_type]
        self.syntax_gate = gate_cls(
            d_model=d_model, nheads=self.nheads, num_roles=num_roles,
            gate_strength=SyntaxRoleVocab.GATE_WEIGHTS, role_dim=role_dim
        )
        self.syntax_res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, u: torch.Tensor, role_labels: torch.Tensor = None):
        u_norm = self.in_norm(u)
        gate_vec, r_syntax, role_logits = self.syntax_gate(u, role_labels)
        proj = self.in_proj(u_norm)
        splits = [
            self.d_inner, self.d_inner,
            self.d_state * self.num_bc_heads, self.d_state * self.num_bc_heads,
            self.nheads, self.nheads, self.nheads, self.num_rope_angles
        ]
        z, x, K_raw, Q_raw, dd_dt, dd_A, _, _ = torch.split(proj, splits, dim=-1)
        z = rearrange(z, "b l (h p)->b l h p", p=self.headdim)
        x = rearrange(x, "b l (h p)->b l h p", p=self.headdim)
        K_raw = rearrange(K_raw, "b l (g n)->b l g n", g=self.num_bc_heads)
        Q_raw = rearrange(Q_raw, "b l (g n)->b l g n", g=self.num_bc_heads)
        K = self.B_norm(K_raw).expand(-1, -1, self.nheads, -1)
        Q = self.C_norm(Q_raw).expand(-1, -1, self.nheads, -1)
        A = -F.softplus(dd_A.float()).clamp(min=self.A_floor, max=8.0)
        DT = F.softplus(dd_dt.float() + self.dt_bias).clamp(min=1e-4, max=4.0)
        ADT = (A * DT).clamp(-8.0, 0.0)

        y = chunked_ssm_scan(
            x.float(), K.float(), Q.float(), ADT, DT,
            gate_vec.float() if self.gate_type != "none" else None,
            self.D, self.nheads, self.headdim, self.d_state
        )
        y = y * torch.sigmoid(z.float())
        y = rearrange(y, "b l h p->b l (h p)")
        y = self.norm(y.to(u.dtype))
        y = self.out_proj(y) + self.syntax_res_scale * r_syntax
        return u + self.layer_scale * y, role_logits


class SyntaxGatedMamba3LM(BaseModel):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 2,
                 d_state: int = 16, headdim: int = 32, expand: int = 2,
                 gate_type: str = "sdg", aux_lambda: float = 0.10,
                 role_dim: int = 32, label_smoothing: float = 0.05,
                 device=None, dtype=None, **kw):
        super().__init__()
        self.use_syntax_gate = True
        self.gate_type = gate_type
        self.aux_lambda = aux_lambda
        self.label_smoothing = label_smoothing

        fkw = {"device": device, "dtype": dtype}
        self.embed = nn.Embedding(vocab_size, d_model, **fkw)
        nn.init.normal_(self.embed.weight, std=0.02)
        self.embed_drop = nn.Dropout(0.05)
        self.layers = nn.ModuleList([
            Mamba3SurrogateBlock(
                d_model=d_model, d_state=d_state, headdim=headdim,
                expand=expand, gate_type=gate_type, role_dim=role_dim, **fkw
            )
            for _ in range(n_layers)
        ])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False, **fkw)
        self.lm_head.weight = self.embed.weight

    def forward(self, input_ids: torch.Tensor, role_labels: torch.Tensor = None) -> ModelOutput:
        h = self.embed_drop(self.embed(input_ids))
        all_rl = []
        for layer in self.layers:
            h, rl = layer(h, role_labels)
            h = h.clamp(-1e4, 1e4)
            if rl is not None:
                all_rl.append(rl)

        logits = self.lm_head(self.norm_f(h)).float().clamp(-100.0, 100.0)
        out = ModelOutput({"logits": logits})

        if role_labels is not None:
            sl = logits[:, :-1, :].contiguous()
            tl = input_ids[:, 1:].contiguous()
            lm_loss = F.cross_entropy(
                sl.view(-1, sl.size(-1)), tl.view(-1),
                ignore_index=0, label_smoothing=self.label_smoothing
            )
            out["lm_loss"] = lm_loss
            if all_rl and self.aux_lambda > 0 and self.gate_type not in ("none", "content_only"):
                aux = [
                    F.cross_entropy(
                        rl[:, :-1, :].float().clamp(-100.0, 100.0).contiguous().view(-1, rl.size(-1)),
                        role_labels[:, 1:].contiguous().view(-1)
                    )
                    for rl in all_rl
                ]
                out["aux_loss"] = torch.stack(aux).mean()
                out["total_loss"] = lm_loss + self.aux_lambda * out["aux_loss"]
            else:
                out["total_loss"] = lm_loss

        return out
