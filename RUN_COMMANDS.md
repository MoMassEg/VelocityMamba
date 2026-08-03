# RUN_COMMANDS.md — VelocityMamba Exact Reproduction Commands

All commands are run from the repository root (`VelocityMamba/`).
All experiments use 5 seeds {7, 13, 21, 42, 123} and 20 epochs.
GPU: NVIDIA Tesla T4 (15.6 GB VRAM). Total wall-clock: ~6 h on T4.

---

## 0. Environment Setup

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows:
.venv\Scripts\activate

pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

---

## 1. EXP-01 + EXP-04 — Main LM Sweep (all models, 5 seeds)

Trains all VelocityMamba variants and all external baselines in one sweep.
Outputs: `results/tables/main_lm_results.csv`

```bash
python train.py --seeds 7 13 21 42 123
```

To run a single model only:
```bash
python train.py --model "VelocityMamba-tuned" --seeds 7 13 21 42 123
```

Available `--model` values:
- `B1-NoGate`, `B2-Uniform`, `B3-Fixed`, `B4-Static`
- `VelocityMamba-default`, `VelocityMamba-tuned`
- `LSTM`, `GRU`, `Transformer`, `Mamba-official`, `RWKV-tiny`

---

## 2. EXP-06 — SDG Component-Isolation Ablation

Runs 2 settings × 9 variants × 5 seeds = 90 training runs.
Outputs: `results/tables/ablation_results.csv`

```bash
python ablate.py configs/ablation.yaml
```

Critical setting is **S4** (λ=0.20, D_r=4). See `results/tables/sdg_ablation_summary_5seed_S4.csv`.

---

## 3. Evaluate a Checkpoint

```bash
python evaluate.py \
    --config configs/default.yaml \
    --checkpoint results/checkpoints/VelocityMamba-tuned/seed7_best.pt \
    --model velocity_mamba \
    --seed 7
```

---

## 4. Run Verification Suite (syntax + unit tests)

```bash
# Quick syntax check
bash scripts/verify.sh

# Full pytest suite
pytest tests/ -v
```

---

## 5. Pre-built Results (Skip Re-running)

The `results/` directory already contains all pre-built CSVs, LaTeX tables,
and figures from the 5-seed run. No re-run is needed to reproduce the paper numbers.

Key files:
| File | Contents |
|------|----------|
| `results/tables/main_lm_results_5seed.csv` | All per-seed rows |
| `results/tables/main_lm_summary_5seed.csv` | μ ± σ across 5 seeds |
| `results/tables/statistical_tests_5seed.csv` | Paired t / Welch / Wilcoxon |
| `results/tables/sdg_ablation_raw.csv` | All EXP-06 raw rows |
| `results/tables/sdg_ablation_summary_5seed_S4.csv` | S4 summary (paper Table 3) |
| `results/latex_tables/table_main_lm_final.tex` | Paper Table 2 |
| `results/latex_tables/table_sdg_ablation_final.tex` | Paper Table 3 |
| `results/latex_tables/table_statistics_final.tex` | Paper Table 4 |
| `results/latex_tables/table_efficiency_final.tex` | Paper Table 5 |

---

## 6. Scope Limitation Notes

**Functional code generation (pass@k):**  
All models score 0% on MBPP pass@k. This is expected at the 500 K parameter scale.
Paper claims are scoped to **code language modelling (PPL)**, not functional generation.
See `results/notes/functional_generation_zero.md`.

**HumanEval:**  
Not evaluated — same scale constraint applies. A 500 K model cannot
produce syntactically valid, runnable Python from scratch.
See `results/notes/humaneval_blocker.md`.

**Second dataset:**  
The exp07 synthetic dataset (20 snippets) is replaced by the full MBPP dataset (957 snippets).
No separate "second dataset" experiment is included. The reviewers' concern about
data diversity is addressed by the train/val split leakage check.
See `results/notes/second_dataset_blocker.md`.
