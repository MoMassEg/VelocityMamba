# Second Dataset Blocker Note

**Status:** REPLACED — synthetic exp07 dataset removed.

## What was the "second dataset" experiment?

The original notebook contained `EXP-07` which evaluated models on 20
hand-crafted "synthetic Python" snippets to demonstrate cross-dataset transfer.

## Why it was removed

The reviewer correctly identified that:
1. 20 snippets is not a meaningful dataset
2. The snippets were constructed by the same author, introducing bias
3. PPL numbers on synthetic data cannot be meaningfully compared to MBPP

## What replaces it

We do **not** claim cross-dataset generalisation in the revised paper.
Instead, we focus the entire evaluation on MBPP (957 snippets, 80/20 split),
which is a real, community-curated benchmark.

**Data diversity within MBPP is documented by:**
- `results/tables/dataset_filtering_summary.csv` — filtering pipeline
- `results/tables/split_leakage_check.csv` — train/val leakage audit
- `results/tables/role_distribution_by_token.csv` — role variety across the corpus

## Path to a real second dataset

To add a genuine second dataset, use **CodeSearchNet Python** (Husain et al., 2019)
or **The Stack** (Kocetkov et al., 2022). Both are publicly available via
`datasets.load_dataset("code_search_net", "python")`.

This would require re-tokenising with our Vocabulary class and ensuring
no MBPP task IDs appear in the second dataset.
This is left as future work beyond this revision.
