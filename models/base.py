import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        out = (xf / xf.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()) * self.weight.float()
        return out.clamp(-1e4, 1e4).to(x.dtype)

class BaseModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.use_syntax_gate = False
        self.gate_type = "none"

    def generate(self, prompt_ids, max_new_tokens=30, temperature=0.8, top_k=40):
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
