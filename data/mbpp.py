import ast
import re
import io
import tokenize
import random
import hashlib
from typing import List, Tuple, Dict, Set, Optional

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
    r"#[^\n]*|\"\"\"[\s\S]*?\"\"\"|'''[\s\S]*?'''|"
    r"\"[^\"\\]*\"|'[^'\\]*'|\w+|[^\w\s]"
)

def tokenize_python(source: str) -> List[str]:
    return _TOKEN_RE.findall(source)

def _build_ast_span_map(source: str) -> Dict[int, str]:
    _pri = {"DEF": 6, "CLASS": 5, "FOR": 4, "IF": 3, "IMPORT": 2, "RETURN": 1, "STRING": 0}
    line_roles: Dict[int, str] = {}
    try:
        tree = ast.parse(source)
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
    except SyntaxError:
        pass
    return line_roles

def _token_spans(source: str) -> List[Tuple[str, int, int]]:
    results = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        for tok in tokens:
            if tok.type in (tokenize.ENCODING, tokenize.ENDMARKER, tokenize.NL,
                            tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT):
                continue
            row, col = tok.start
            results.append((tok.string, row, col))
        return results
    except (tokenize.TokenError, IndentationError):
        lines = source.split("\n")
        cumlen = [0]
        for ln in lines:
            cumlen.append(cumlen[-1] + len(ln) + 1)
        for m in _TOKEN_RE.finditer(source):
            off = m.start()
            lo, hi = 0, len(cumlen) - 1
            while lo < hi:
                mid = (lo + hi) // 2
                if cumlen[mid] <= off:
                    lo = mid + 1
                else:
                    hi = mid
            col = off - cumlen[lo - 1] if lo > 0 else off
            results.append((m.group(), lo, col))
        return results

def assign_syntax_roles(source: str, tokens: List[str]) -> List[int]:
    role_ids = [_ROLE2ID["OTHER"]] * len(tokens)
    line_roles = _build_ast_span_map(source)
    spans = _token_spans(source)
    span_idx = 0

    for i, tok in enumerate(tokens):
        if tok.startswith("#"):
            role_ids[i] = _ROLE2ID["COMMENT"]
            continue
        elif tok.startswith(('"""', "'''", '"', "'")):
            role_ids[i] = _ROLE2ID["STRING"]
            continue
        elif tok == "def":
            role_ids[i] = _ROLE2ID["DEF"]
            continue
        elif tok == "class":
            role_ids[i] = _ROLE2ID["CLASS"]
            continue
        elif tok in ("for", "while"):
            role_ids[i] = _ROLE2ID["FOR"]
            continue
        elif tok in ("if", "elif", "else"):
            role_ids[i] = _ROLE2ID["IF"]
            continue
        elif tok in ("import", "from"):
            role_ids[i] = _ROLE2ID["IMPORT"]
            continue
        elif tok == "return":
            role_ids[i] = _ROLE2ID["RETURN"]
            continue

        while span_idx < len(spans) and spans[span_idx][0] != tok:
            span_idx += 1
        if span_idx < len(spans):
            _, lineno, _ = spans[span_idx]
            span_idx += 1
            if lineno in line_roles:
                role_ids[i] = _ROLE2ID[line_roles[lineno]]

    return role_ids

def snippet_roles_present(source: str) -> Set[str]:
    toks = tokenize_python(source)
    roles = assign_syntax_roles(source, toks)
    return {_ROLES[r] for r in roles if r != _ROLE2ID["OTHER"]}

UNIT_TEST_CASES = [
    ("def_return", "def add(a, b):\n    return a + b", [("def", "DEF"), ("return", "RETURN")]),
    ("class_init", "class Counter:\n    def __init__(self):\n        self.x = 0", [("class", "CLASS"), ("def", "DEF")]),
    ("for_loop", "for x in items:\n    total += x", [("for", "FOR")]),
    ("if_else", "if x > 0:\n    return x\nelse:\n    return -x", [("if", "IF"), ("return", "RETURN")]),
    ("import_from", "import math\nfrom collections import Counter", [("import", "IMPORT"), ("from", "IMPORT")]),
    ("string_literal", 's = "hello"\nt = \'\'\'multi\nline\'\'\'', [('"hello"', "STRING")]),
    ("comment", "# this is a comment\nx = 1", [("# this is a comment", "COMMENT")]),
]

def run_exp02_role_validation() -> dict:
    all_pass = True
    for name, source, checks in UNIT_TEST_CASES:
        try:
            toks = tokenize_python(source)
            roles = assign_syntax_roles(source, toks)
            for tok_sub, exp in checks:
                for i, t in enumerate(toks):
                    if tok_sub in t:
                        got = _ROLES[roles[i]]
                        if got != exp:
                            all_pass = False
                        break
        except Exception:
            all_pass = False
    return {"status": "PASS" if all_pass else "FAIL", "all_pass": all_pass}

_MBPP_FALLBACK: List[str] = [
    "def bubble_sort(arr):\n    n = len(arr)\n    for i in range(n):\n        for j in range(0, n - i - 1):\n            if arr[j] > arr[j + 1]: arr[j], arr[j + 1] = arr[j + 1], arr[j]\n    return arr",
    "class Stack:\n    def __init__(self): self.items = []\n    def push(self, item): self.items.append(item)\n    def pop(self):\n        if not self.is_empty(): return self.items.pop()\n    def is_empty(self): return len(self.items) == 0",
    "import math\ndef fibonacci(n):\n    if n <= 0: return []\n    elif n == 1: return [0]\n    seq = [0, 1]\n    for i in range(2, n): seq.append(seq[-1] + seq[-2])\n    return seq",
    "from typing import List\ndef word_frequency(text):\n    freq = {}\n    for word in text.split(): freq[word] = freq.get(word, 0) + 1\n    return freq",
    "def quicksort(arr):\n    if len(arr) <= 1: return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    mid = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + mid + quicksort(right)",
    "class LRUCache:\n    def __init__(self, capacity): self.cap = capacity; self.cache = {}\n    def get(self, key):\n        if key not in self.cache: return -1\n        self.cache[key] = self.cache.pop(key); return self.cache[key]\n    def put(self, key, value):\n        if key in self.cache: self.cache.pop(key)\n        elif len(self.cache) >= self.cap: self.cache.pop(next(iter(self.cache)))\n        self.cache[key] = value",
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target: return mid\n        elif arr[mid] < target: lo = mid + 1\n        else: hi = mid - 1\n    return -1",
    "import collections\ndef bfs(graph, start):\n    visited = set(); queue = collections.deque([start]); visited.add(start); order = []\n    while queue:\n        node = queue.popleft(); order.append(node)\n        for nb in graph.get(node, []):\n            if nb not in visited: visited.add(nb); queue.append(nb)\n    return order",
    "def merge_sort(arr):\n    if len(arr) <= 1: return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid]); right = merge_sort(arr[mid:])\n    result = []; i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]: result.append(left[i]); i += 1\n        else: result.append(right[j]); j += 1\n    return result + left[i:] + right[j:]",
    "def is_palindrome(s):\n    s = s.lower().replace(' ', '')\n    return s == s[::-1]",
    "def factorial(n):\n    if n <= 1: return 1\n    return n * factorial(n - 1)",
    "def prime_factors(n):\n    factors = []; d = 2\n    while d * d <= n:\n        while (n % d) == 0: factors.append(d); n //= d\n        d += 1\n    if n > 1: factors.append(n)\n    return factors",
    "def remove_vowels(text):\n    return ''.join([c for c in text if c.lower() not in 'aeiou'])",
    "def find_max_subarray(nums):\n    max_so_far = nums[0]; curr_max = nums[0]\n    for x in nums[1:]:\n        curr_max = max(x, curr_max + x)\n        max_so_far = max(max_so_far, curr_max)\n    return max_so_far",
    "def matrix_transpose(m):\n    return [[m[j][i] for j in range(len(m))] for i in range(len(m[0]))]"
]

def load_mbpp(min_chars: int = 30, max_chars: int = 800) -> Tuple[List[str], List[int]]:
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
                    if tid in seen_ids or not (min_chars <= len(code) <= max_chars):
                        continue
                    try:
                        ast.parse(code)
                    except SyntaxError:
                        continue
                    if not bool(set(re.findall(r"\b\w+\b", code)) & require_keywords):
                        continue
                    seen_ids.add(tid)
                    snippets.append(code)
                    task_ids.append(tid)
            except Exception:
                pass
        if len(snippets) < 10:
            raise ValueError("Too few snippets: " + str(len(snippets)))
        return snippets, task_ids
    except Exception:
        return _MBPP_FALLBACK, list(range(len(_MBPP_FALLBACK)))

# Alias for backward compatibility
load_all_mbpp_snippets = load_mbpp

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

    @property
    def pad_id(self) -> int:
        return self.tok2id.get(self.PAD, 0)

    @property
    def bos_id(self) -> int:
        return self.tok2id.get(self.BOS, 1)

    @property
    def eos_id(self) -> int:
        return self.tok2id.get(self.EOS, 2)

    @property
    def unk_id(self) -> int:
        return self.tok2id.get(self.UNK, 3)

    def encode(self, tokens: List[str]) -> List[int]:
        unk = self.unk_id
        return [self.tok2id.get(t, unk) for t in tokens]

    def decode(self, ids: List[int]) -> List[str]:
        return [self.id2tok.get(i, self.UNK) for i in ids]

def snippet_level_split(snippets: List[str], task_ids: List[int],
                        val_frac: float = 0.15, seed: int = 42):
    rng = random.Random(seed)
    indices = list(range(len(snippets)))
    rng.shuffle(indices)

    snip_roles = [snippet_roles_present(snippets[i]) for i in indices]
    role_snip = {r: [] for r in _ROLES if r != "OTHER"}
    for pos, (idx, roles) in enumerate(zip(indices, snip_roles)):
        for r in roles:
            if r != "OTHER":
                role_snip[r].append(pos)

    n_val = max(int(len(snippets) * val_frac), min(3, len(snippets) // 2))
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

    tr = [snippets[indices[p]] for p in range(len(indices)) if p not in val_positions]
    va = [snippets[indices[p]] for p in sorted(val_positions)]
    tr_ids = [task_ids[indices[p]] for p in range(len(indices)) if p not in val_positions]
    va_ids = [task_ids[indices[p]] for p in sorted(val_positions)]

    return tr, va, tr_ids, va_ids
