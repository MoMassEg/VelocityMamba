# README_RESULTS.md — VelocityMamba Results Package

This file documents every file in `results/` and how to interpret it.

---

## Metric Definition

> **PPL = exp(mean per-token cross-entropy)** over the validation set.
> This is **unsmoothed NLL perplexity** — *not* label-smoothed.
> All results use `label_smoothing=0.05` during training but the reported
> PPL is computed from raw NLL (no smoothing applied at eval time).

---

## Tables

### Main LM Comparison (EXP-01 + EXP-04)

| File | Seeds | Description |
|------|-------|-------------|
| `tables/main_lm_results_5seed.csv` | 5 | Raw per-seed row for every model |
| `tables/main_lm_summary_5seed.csv` | 5 | μ ± σ, best PPL, val acc, role acc |
| `tables/statistical_tests_5seed.csv` | 5 | Paired t-test, Welch t-test, Wilcoxon, Cohen's d |

**Column definitions:**

| Column | Meaning |
|--------|---------|
| `val_ppl_unsmoothed` | PPL from raw NLL (reported number) |
| `val_acc` | Next-token top-1 accuracy |
| `role_acc` | Syntax-role classification accuracy (gate head) |
| `params` | Trainable parameter count |
| `best_epoch` | Epoch of best validation checkpoint |
| `peak_mem_mb` | Peak GPU memory (MB) |
| `latency_ms` | Single-batch latency at seq_len=64, batch=16 |

### SDG Ablation (EXP-06)

| File | Setting | Seeds | Description |
|------|---------|-------|-------------|
| `tables/sdg_ablation_raw.csv` | S1+S4 | 3–5 | All per-seed ablation rows |
| `tables/sdg_ablation_summary_5seed_S4.csv` | S4 | 5 | Paper Table 3 source |

**Critical setting S4:** λ=0.20, D_r=4, seeds {7,13,21,42,123}.

**Variant key:**

| ID | Gate | Description |
|----|------|-------------|
| V0 | none | No gate (baseline) |
| V1 | content_only | Hidden-state gate, no role info |
| V2 | static | Learnable per-role scalar |
| V3 | sdg_nod | Role embedding only, no Δ |
| V4 | velocity_only | Velocity Δ only, no role emb |
| V5 | sdg (λ=0) | Full SDG, aux loss off |
| V6 | sdg | **Full SDG — proposed** |
| V7 | frozen_emb | Full SDG, frozen role embeddings |
| V8 | shuffled | Shuffled labels (negative control) |

**Interpretation:** V8 ≈ V0 (shuffled roles give no benefit) proves the gain
from V6 is causal — it comes from *correctly aligned* syntax information.

### Efficiency (EXP-12)

| File | Description |
|------|-------------|
| `tables/efficiency_scaling_final.csv` | Latency and throughput vs seq_len and batch_size |
| `tables/sdg_overhead_decomposition_final.csv` | SDG gate overhead (~21% over B1-NoGate) |

### Data Quality

| File | Description |
|------|-------------|
| `tables/dataset_filtering_summary.csv` | Filtering pipeline: 964 → 957 snippets |
| `tables/split_leakage_check.csv` | 0 exact-hash overlaps; 3 near-duplicate (flagged) |
| `tables/role_distribution_by_token.csv` | Token-level role frequencies by split |
| `tables/role_distribution_by_window_fixed.csv` | Window-level (L=64) role presence (corrected) |
| `tables/exp02_unit_tests.csv` | 10/10 role labeller unit tests pass |
| `tables/role_labeler_validation.csv` | Manual spot-check: 100% accuracy on 20 examples |

### Functional Generation (EXP-03)

| File | Description |
|------|-------------|
| `tables/mbpp_functional_passk_real.csv` | pass@{1,5,10} on real MBPP — all 0.0% |

All models score 0% pass@k. This is expected and documented:
**paper claims are scoped to code language modelling (PPL), not functional generation.**

---

## LaTeX Tables

All tables are in `latex_tables/` and use `booktabs` formatting.

| File | Paper Table | Notes |
|------|-------------|-------|
| `table_role_distribution_final.tex` | Table 1 | Token % and window presence % |
| `table_main_lm_final.tex` | Table 2 | 11 models, 5 seeds, unsmoothed PPL |
| `table_sdg_ablation_final.tex` | Table 3 | S4, 5 seeds, params per variant |
| `table_statistics_final.tex` | Table 4 | Paired t / Welch / Cohen's d |
| `table_efficiency_final.tex` | Table 5 | Throughput and latency |
| `table_functional_generation_final.tex` | Appendix | 0% pass@k with explanation |

**Bolding rule:** The single best PPL entry per table section is bolded.

---

## Figures

| File | Description |
|------|-------------|
| `figures/main_lm_barplot.pdf` | Bar chart: μ PPL ± σ for all 11 models |
| `figures/runtime_vs_length.pdf` | Latency (ms) vs sequence length L |

---

## Notes / Blocker Statements

| File | Topic |
|------|-------|
| `notes/rwkv_implementation.md` | RWKV-tiny is intentionally weak; explains design choices |
| `notes/mamba2_baseline_blocker.md` | Mamba-official successfully integrated |
| `notes/functional_generation_zero.md` | Why 0% pass@k is expected and acceptable |
| `notes/humaneval_blocker.md` | HumanEval not feasible at 500 K params |
| `notes/second_dataset_blocker.md` | Why synthetic exp07 dataset is replaced |

---

## Reproducibility Assets

| Asset | Location |
|-------|----------|
| Split files | `splits/mbpp_{train,val}_ids_seed{N}.json` (5 seeds) |
| Environment | `pip_freeze.txt`, `environment_report.json` |
| Configs | `configs/default.yaml`, `configs/best.yaml`, `configs/ablation.yaml` |
| Git state | `git_state_before.txt`, `git_state_after.txt` |
