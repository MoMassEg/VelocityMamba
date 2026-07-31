import ast
import re
import random
import hashlib
from typing import List, Tuple, Dict, Set

import torch

_ROLES = ["OTHER", "DEF", "CLASS", "FOR", "IF", "IMPORT", "STRING", "COMMENT", "RETURN"]
_ROLE2ID = {r: i for i, r in enumerate(_ROLES)}
_GATE_STRENGTH = {
    "OTHER": 1.0, "DEF": 1.6, "CLASS": 1.5, "FOR": 1.4, "IF": 1.3,
    "IMPORT": 1.2, "STRING": 0.4, "COMMENT": 0.2, "RETURN": 1.4,
}

_GATE_WEIGHTS = torch.tensor([_GATE_STRENGTH[r] for r in _ROLES], dtype=torch.float32)

class SyntaxRoleVocab:
    ROLES = _ROLES
    ROLE2ID = _ROLE2ID
    GATE_STRENGTH = _GATE_STRENGTH
    GATE_WEIGHTS = _GATE_WEIGHTS   # shape (NUM_ROLES,) — used to init gate heads
    NUM_ROLES = len(_ROLES)

_TOKEN_RE = re.compile(
    r"#[^\n]*|\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|\"[^\"]*\"|'[^']*'|\w+|[^\w\s]"
)

def tokenize_python(source: str) -> List[str]:
    return _TOKEN_RE.findall(source)

def assign_syntax_roles(source: str, tokens: List[str]) -> List[int]:
    role_ids = [_ROLE2ID["OTHER"]] * len(tokens)
    for i, tok in enumerate(tokens):
        if tok.startswith("#"):
            role_ids[i] = _ROLE2ID["COMMENT"]
        elif tok.startswith(('"""', "'''", '"', "'")):
            role_ids[i] = _ROLE2ID["STRING"]
        elif tok == "def":
            role_ids[i] = _ROLE2ID["DEF"]
        elif tok == "class":
            role_ids[i] = _ROLE2ID["CLASS"]
        elif tok == "for":
            role_ids[i] = _ROLE2ID["FOR"]
        elif tok in ("if", "elif", "else"):
            role_ids[i] = _ROLE2ID["IF"]
        elif tok in ("import", "from"):
            role_ids[i] = _ROLE2ID["IMPORT"]
        elif tok == "return":
            role_ids[i] = _ROLE2ID["RETURN"]

    try:
        tree = ast.parse(source)
        _pri = {"DEF": 6, "CLASS": 5, "FOR": 4, "IF": 3, "IMPORT": 2, "RETURN": 1, "STRING": 0}
        line_roles: Dict[int, str] = {}
        for node in ast.walk(tree):
            ln = getattr(node, "lineno", None)
            if ln is None:
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                role = "DEF"
            elif isinstance(node, ast.ClassDef):
                role = "CLASS"
            elif isinstance(node, (ast.For, ast.While, ast.AsyncFor)):
                role = "FOR"
            elif isinstance(node, ast.If):
                role = "IF"
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                role = "IMPORT"
            elif isinstance(node, ast.Return):
                role = "RETURN"
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                role = "STRING"
            else:
                continue
            ex = line_roles.get(ln)
            if ex is None or _pri.get(role, -1) > _pri.get(ex, -1):
                line_roles[ln] = role

        nl = [ci for ci, ch in enumerate(source) if ch == "\n"]
        def c2l(off):
            lo, hi = 0, len(nl)
            while lo < hi:
                mid = (lo + hi) // 2
                if nl[mid] < off:
                    lo = mid + 1
                else:
                    hi = mid
            return lo + 1

        ss = 0
        for i, tok in enumerate(tokens):
            idx = source.find(tok, ss)
            if idx == -1:
                continue
            ss = idx + len(tok)
            ln = c2l(idx)
            if ln in line_roles and role_ids[i] != _ROLE2ID["COMMENT"]:
                role_ids[i] = _ROLE2ID[line_roles[ln]]
    except SyntaxError:
        pass
    return role_ids

def snippet_roles_present(source: str) -> Set[str]:
    toks = tokenize_python(source)
    roles = assign_syntax_roles(source, toks)
    return {_ROLES[r] for r in roles if r != _ROLE2ID["OTHER"]}

_FALLBACK: List[str] = [
    "def bubble_sort(arr):\n    n=len(arr)\n    for i in range(n):\n        for j in range(0,n-i-1):\n            if arr[j]>arr[j+1]: arr[j],arr[j+1]=arr[j+1],arr[j]\n    return arr",
    "class Stack:\n    def __init__(self): self.items=[]\n    def push(self,item): self.items.append(item)\n    def pop(self):\n        if not self.is_empty(): return self.items.pop()\n    def is_empty(self): return len(self.items)==0",
]

def load_all_mbpp_snippets(min_chars=30, max_chars=800) -> Tuple[List[str], List[int]]:
    require_keywords = {"def", "class", "for", "if", "while", "import", "return"}
    try:
        from datasets import load_dataset
        snippets, task_ids = [], []
        seen_ids = set()
        for split in ["train", "validation", "test"]:
            try:
                ds = load_dataset("google-research-datasets/mbpp", "full", split=split, trust_remote_code=False)
                for row in ds:
                    tid = row.get("task_id", -1)
                    code = row.get("code", "").strip()
                    if tid in seen_ids:
                        continue
                    seen_ids.add(tid)
                    if not (min_chars <= len(code) <= max_chars):
                        continue
                    try:
                        ast.parse(code)
                    except SyntaxError:
                        continue
                    if not bool(set(re.findall(r"\b\w+\b", code)) & require_keywords):
                        continue
                    snippets.append(code)
                    task_ids.append(tid)
            except Exception as e:
                pass
        if len(snippets) < 10:
            raise ValueError("Too few snippets")
        return snippets, task_ids
    except Exception:
        return _FALLBACK, list(range(len(_FALLBACK)))

class Vocabulary:
    PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
    def __init__(self, snippets: List[str]):
        counter: Dict[str, int] = {}
        for s in snippets:
            for t in tokenize_python(s):
                counter[t] = counter.get(t, 0) + 1
        self.tok2id = {self.PAD: 0, self.BOS: 1, self.EOS: 2, self.UNK: 3}
        for tok in sorted(counter):
            if tok not in self.tok2id:
                self.tok2id[tok] = len(self.tok2id)
        self.id2tok = {v: k for k, v in self.tok2id.items()}
        self.vocab_size = len(self.tok2id)

    def encode(self, tokens):
        return [self.tok2id.get(t, 3) for t in tokens]

    def decode(self, ids):
        return [self.id2tok.get(i, self.UNK) for i in ids]

def snippet_level_split(snippets, task_ids, val_frac=0.15, seed=42):
    rng = random.Random(seed)
    indices = list(range(len(snippets)))
    rng.shuffle(indices)

    snip_roles = [snippet_roles_present(snippets[i]) for i in indices]
    role_snip = {r: [] for r in _ROLES if r != "OTHER"}
    for pos, (idx, roles) in enumerate(zip(indices, snip_roles)):
        for r in roles:
            if r != "OTHER":
                role_snip[r].append(pos)

    n_val = max(int(len(snippets) * val_frac), 10)
    val_positions = set()
    for role, positions in role_snip.items():
        n_role_val = max(1, int(len(positions) * val_frac))
        for p in positions[:n_role_val]:
            val_positions.add(p)

    for pos in range(len(indices)):
        if len(val_positions) >= n_val:
            break
        if pos not in val_positions:
            val_positions.add(pos)

    train_indices = [indices[p] for p in range(len(indices)) if p not in val_positions]
    val_indices = [indices[p] for p in sorted(val_positions)]

    tr = [snippets[i] for i in train_indices]
    va = [snippets[i] for i in val_indices]
    tr_ids = [task_ids[i] for i in train_indices]
    va_ids = [task_ids[i] for i in val_indices]

    return tr, va, tr_ids, va_ids
