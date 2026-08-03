#!/usr/bin/env bash
# scripts/verify.sh
# -----------------
# Quick smoke-test / verification script for the VelocityMamba repo.
# Checks: Python syntax, imports, data loading, and role labeller unit tests.
#
# Usage:
#   bash scripts/verify.sh
#
# Exit code: 0 = all checks pass, 1 = any check failed.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PASS=0
FAIL=0

_ok()  { echo "[  OK  ] $1"; ((PASS++)) || true; }
_err() { echo "[ FAIL ] $1"; ((FAIL++)) || true; }

echo "=========================================="
echo " VelocityMamba verification suite"
echo " Working dir: $ROOT"
echo "=========================================="

# ── 1. Python syntax check ────────────────────────────────────────────────────
echo ""
echo "--- 1. Python syntax check ---"
for f in train.py evaluate.py ablate.py data/mbpp.py \
          models/gates.py models/mamba_block.py models/baselines.py models/base.py; do
    if python -m py_compile "$f" 2>/dev/null; then
        _ok "$f"
    else
        _err "$f — syntax error"
        python -m py_compile "$f" || true
    fi
done

# ── 2. Config YAML parse ──────────────────────────────────────────────────────
echo ""
echo "--- 2. Config YAML parse ---"
for f in configs/default.yaml configs/best.yaml configs/ablation.yaml; do
    if python -c "import yaml; yaml.safe_load(open('$f'))" 2>/dev/null; then
        _ok "$f"
    else
        _err "$f — YAML parse error"
    fi
done

# ── 3. Import check ───────────────────────────────────────────────────────────
echo ""
echo "--- 3. Module import check ---"
for mod in "data.mbpp" "models.gates" "models.mamba_block" "models.baselines"; do
    if python -c "import $mod" 2>/dev/null; then
        _ok "$mod"
    else
        _err "$mod — import failed"
        python -c "import $mod" || true
    fi
done

# ── 4. Role labeller unit tests (exp02) ───────────────────────────────────────
echo ""
echo "--- 4. Role labeller unit tests ---"
python - <<'EOF'
import sys
from data.mbpp import tokenize_python, assign_syntax_roles

tests = [
    ("def foo():\n    return 1", "def", "DEF"),
    ("class Foo:\n    pass", "class", "CLASS"),
    ("for i in range(10):\n    pass", "for", "FOR"),
    ("if x > 0:\n    pass", "if", "IF"),
    ("import os\nfrom sys import path", "import", "IMPORT"),
    ('x = "hello"', '"hello"', "STRING"),
    ("# comment", "# comment", "COMMENT"),
    ("def f():\n    return x", "return", "RETURN"),
    ("x = 1 + 2", "x", "OTHER"),
]

_ROLES = ["OTHER","DEF","CLASS","FOR","IF","IMPORT","STRING","COMMENT","RETURN"]
ok, fail = 0, 0
for src, trigger_tok, expected_role in tests:
    toks = tokenize_python(src)
    roles = assign_syntax_roles(src, toks)
    # Find the trigger token
    found = False
    for tok, rid in zip(toks, roles):
        if tok == trigger_tok or tok.startswith(trigger_tok[:3]):
            actual = _ROLES[rid]
            if actual == expected_role:
                print(f"  [OK] {trigger_tok!r} → {expected_role}")
                ok += 1
            else:
                print(f"  [FAIL] {trigger_tok!r}: expected {expected_role}, got {actual}")
                fail += 1
            found = True
            break
    if not found:
        print(f"  [FAIL] trigger token {trigger_tok!r} not found in tokens")
        fail += 1

print(f"\n  Role labeller: {ok} passed, {fail} failed")
sys.exit(0 if fail == 0 else 1)
EOF
if [ $? -eq 0 ]; then
    _ok "role labeller (9 tests)"
else
    _err "role labeller — see output above"
fi

# ── 5. Results tables existence ───────────────────────────────────────────────
echo ""
echo "--- 5. Key results files exist ---"
for f in \
    results/tables/main_lm_results_5seed.csv \
    results/tables/main_lm_summary_5seed.csv \
    results/tables/statistical_tests_5seed.csv \
    results/tables/sdg_ablation_raw.csv \
    results/tables/sdg_ablation_summary_5seed_S4.csv \
    results/tables/dataset_filtering_summary.csv \
    results/tables/split_leakage_check.csv \
    results/latex_tables/table_main_lm_final.tex \
    results/latex_tables/table_sdg_ablation_final.tex \
    results/latex_tables/table_statistics_final.tex \
    results/latex_tables/table_efficiency_final.tex \
    results/notes/humaneval_blocker.md \
    results/notes/second_dataset_blocker.md \
    results/notes/functional_generation_zero.md; do
    if [ -f "$f" ]; then
        _ok "$f"
    else
        _err "$f — missing"
    fi
done

# ── Summary ───────────────────────────────────────────────────────────────────
echo ""
echo "=========================================="
echo " PASS: $PASS  FAIL: $FAIL"
echo "=========================================="

if [ "$FAIL" -gt 0 ]; then
    exit 1
fi
exit 0
