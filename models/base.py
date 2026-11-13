import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, List


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization with numerical stabilization."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = (xf / xf.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()) * self.weight.float()
        return out.clamp(-1e4, 1e4).to(x.dtype)


class EMA:
    """Exponential Moving Average of model parameters (stored in float32)."""
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.decay = decay
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.data.clone().float() for p in self.params]

    def update(self, model: nn.Module):
        with torch.no_grad():
            for p, s in zip(self.params, self.shadow):
                s.mul_(self.decay).add_(p.data.float(), alpha=1.0 - self.decay)

    def apply(self, model: nn.Module) -> List[torch.Tensor]:
        orig = [p.data.clone() for p in self.params]
        with torch.no_grad():
            for p, s in zip(self.params, self.shadow):
                p.data.copy_(s.to(p.dtype))
        return orig

    def restore(self, model: nn.Module, orig: List[torch.Tensor]):
        with torch.no_grad():
            for p, o in zip(self.params, orig):
                p.data.copy_(o)


class ModelOutput(dict):
    """
    Dictionary-like container for model outputs.
    Supports attribute access as well as tuple unpacking (logits, loss)
    for backward compatibility with test suites and training loops.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def __iter__(self):
        # Enables: logits, loss = model(x, roles)
        yield self["logits"]
        yield self.get("total_loss", self.get("lm_loss", None))

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"'ModelOutput' object has no attribute '{name}'")

    def __setattr__(self, name: str, value: Any):
        self[name] = value


class BaseModel(nn.Module):
    """Base model class providing generation and configuration defaults."""
    def __init__(self):
        super().__init__()
        self._use_syntax_gate = False
        self._gate_type = "none"

    @property
    def use_syntax_gate(self) -> bool:
        return getattr(self, "_use_syntax_gate", False)

    @use_syntax_gate.setter
    def use_syntax_gate(self, val: bool):
        self._use_syntax_gate = val

    @property
    def gate_type(self) -> str:
        return getattr(self, "_gate_type", "none")

    @gate_type.setter
    def gate_type(self, val: str):
        self._gate_type = val

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int = 30,
                 temperature: float = 0.8, top_k: int = 40) -> torch.Tensor:
        self.eval()
        ids = prompt_ids.clone()
        for _ in range(max_new_tokens):
            out = self.forward(ids)
            logits = out["logits"][:, -1, :] / max(temperature, 1e-6)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, -1:]] = float("-inf")
            ids = torch.cat([ids, torch.multinomial(torch.softmax(logits, -1), 1)], dim=-1)
        return ids
