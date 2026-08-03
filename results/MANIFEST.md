# Results Manifest

Generated: 2026-08-03 (Reviewer-ready v2 — 5 seeds, fixed metrics)

## Summary

This manifest describes the complete results package for the VelocityMamba paper revision.
All results use unsmoothed NLL perplexity as the primary metric.
EXP-01 and EXP-04 use 5 seeds {7, 13, 21, 42, 123}. EXP-06 uses 5 seeds for S4 (critical).

## Key Tables

| File | Description |
|------|-------------|
| `results/tables/main_lm_results_5seed.csv` | Raw per-seed EXP-01 + EXP-04 results |
| `results/tables/main_lm_summary_5seed.csv` | 5-seed summary with mean ± std |
| `results/tables/statistical_tests_5seed.csv` | Paired t-test + Welch + Wilcoxon + Cohen's d |
| `results/tables/sdg_ablation_raw.csv` | All EXP-06 per-seed ablation rows |
| `results/tables/sdg_ablation_summary_5seed_S4.csv` | 5-seed summary for critical S4 setting |
| `results/tables/dataset_filtering_summary.csv` | MBPP dataset filtering pipeline |
| `results/tables/role_distribution_by_token.csv` | Token-level role frequencies |
| `results/tables/role_distribution_by_window_fixed.csv` | Window-level role presence (fixed) |
| `results/tables/efficiency_scaling_final.csv` | Latency / throughput vs seq_len |
| `results/tables/sdg_overhead_decomposition_final.csv` | SDG gate overhead breakdown |
| `results/tables/mbpp_functional_passk_real.csv` | Functional pass@k on real MBPP tasks |
| `results/tables/split_leakage_check.csv` | Train/val data-leakage audit |
| `results/tables/exp02_unit_tests.csv` | Role labeler unit test results |

## LaTeX Tables

| File | Paper Table |
|------|-------------|
| `results/latex_tables/table_main_lm_final.tex` | Table 2 — Main LM comparison |
| `results/latex_tables/table_sdg_ablation_final.tex` | Table 3 — SDG ablation (S4, 5-seed) |
| `results/latex_tables/table_statistics_final.tex` | Table 4 — Statistical tests |
| `results/latex_tables/table_efficiency_final.tex` | Table 5 — Inference efficiency |
| `results/latex_tables/table_role_distribution_final.tex` | Table 1 — Role distribution |
| `results/latex_tables/table_functional_generation_final.tex` | Appendix — Functional pass@k |

## Figures

| File | Description |
|------|-------------|
| `results/figures/main_lm_barplot.pdf` | Bar chart of main LM results |
| `results/figures/runtime_vs_length.pdf` | Latency vs sequence length curves |

## Notes

| File | Description |
|------|-------------|
| `results/notes/rwkv_implementation.md` | RWKV-tiny baseline specification details |
| `results/notes/mamba2_baseline_blocker.md` | Mamba-official baseline status |

## JSON Logs (per-seed checkpoints)

All EXP-01, EXP-04, EXP-06 per-seed JSON logs are in `results/json/EXP-*/`.
Seeds: {7, 13, 21, 42, 123} for EXP-01 and EXP-04.
Seeds: {7, 13, 21, 42, 123} for EXP-06 S4.

## Data Splits

Split files (task IDs) for all 5 seeds are in `results/splits/`.

## Environment

- `results/pip_freeze.txt` — exact package versions
- `results/environment_report.json` — hardware and Python info
