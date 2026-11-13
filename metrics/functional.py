"""
metrics/functional.py
--------------------
Functional execution engine: safe subprocess test execution, syntax verification,
and benchmark evaluation (Pass@1, Exact Match, Syntax Validity Rate).
"""

import ast
import re
import sys
import subprocess
from typing import List, Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn

from data.mbpp import tokenize_python, Vocabulary


def _syntax_ok(code: str) -> bool:
    """Verify whether a code snippet parses into a valid Python AST."""
    try:
        ast.parse(code)
        return True
    except Exception:
        return False


def _try_exec_python(code: str, test: str, timeout: float = 1.0) -> dict:
    """
    Safely execute a generated Python snippet with an assertion test in a separate subprocess.
    Returns status dictionary classifying results into passed, assertion, syntax, timeout, or runtime error.
    """
    res = {"passed": False, "error_type": None}
    if not _syntax_ok(code):
        res["error_type"] = "syntax"
        return res

    script = f"{code}\n\n{test}\n"
    try:
        p = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, timeout=timeout, text=True
        )
        if p.returncode == 0:
            res["passed"] = True
        else:
            if "AssertionError" in p.stderr:
                res["error_type"] = "assertion"
            elif "SyntaxError" in p.stderr:
                res["error_type"] = "syntax"
            else:
                res["error_type"] = "runtime_error"
    except subprocess.TimeoutExpired:
        res["error_type"] = "timeout"
    except Exception as e:
        res["error_type"] = type(e).__name__

    return res


def evaluate_functional_benchmark(
    model: nn.Module,
    tasks: List[Dict[str, Any]],
    benchmark_name: str,
    vocab_obj: Vocabulary,
    n_samples: int = 1,
    device: str = "cpu",
    fast_mode: bool = False
) -> Dict[str, Any]:
    """
    Evaluate code generation functional metrics (Pass@1, Exact Match, Syntax Validity Rate).
    Works on benchmark task schemas containing 'prompt', 'canonical_solution', and 'tests'.
    """
    model.eval()
    model.to(device)
    task_results = []
    all_gen_rows = []

    max_eval_tasks = 10 if fast_mode else len(tasks)
    max_tokens = 25 if fast_mode else 40

    for task in tasks[:max_eval_tasks]:
        prompt = task.get("prompt", "")
        tests = task.get("tests", [])
        if not tests or not prompt:
            continue
        toks = tokenize_python(prompt)
        if not toks:
            continue

        prompt_ids = torch.tensor([vocab_obj.encode(toks)], dtype=torch.long, device=device)
        c = 0
        em = 0

        for _ in range(n_samples):
            try:
                out = model.generate(prompt_ids, max_new_tokens=max_tokens, temperature=0.7, top_k=30)
                gen_ids = out[0, len(toks):].tolist()
                gen_toks = [
                    t for t in vocab_obj.decode(gen_ids)
                    if t not in (vocab_obj.PAD, vocab_obj.BOS, vocab_obj.EOS, vocab_obj.UNK)
                ]
                full_code = prompt.rstrip() + "\n    " + " ".join(gen_toks)
                syntax = _syntax_ok(full_code)
                all_pass = False

                if syntax and len(tests) > 0 and len(gen_toks) > 1:
                    all_pass = True
                    for test in tests:
                        r = _try_exec_python(full_code, test, timeout=1.0)
                        if not r["passed"]:
                            all_pass = False
                            break

                if all_pass:
                    c += 1

                canonical = task.get("canonical_solution", "").strip()
                if canonical and re.sub(r"\s+", "", " ".join(gen_toks)) == re.sub(r"\s+", "", canonical):
                    em += 1

                all_gen_rows.append({
                    "task_id": task["task_id"],
                    "syntax": syntax,
                    "passed": all_pass
                })
            except Exception:
                pass

        task_results.append({
            "task_id": task["task_id"],
            "n": n_samples,
            "c": c,
            "em": em
        })

    n_tot = len(all_gen_rows)
    pass1_scores = [(r["c"] / r["n"]) for r in task_results] if task_results else [0.0]
    em_scores = [(r["em"] / r["n"]) for r in task_results] if task_results else [0.0]

    return {
        "benchmark": benchmark_name,
        "n_tasks": len(task_results),
        "pass@1": round(float(np.mean(pass1_scores)), 4),
        "exact_match": round(float(np.mean(em_scores)), 4),
        "syntax_rate": round(sum(r["syntax"] for r in all_gen_rows) / max(n_tot, 1), 3),
        "test_pass_rate": round(sum(r["passed"] for r in all_gen_rows) / max(n_tot, 1), 3),
    }
