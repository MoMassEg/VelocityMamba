# VelocityMamba

> **Syntax-Directed Gating for Mamba-style State-Space Language Models on Python Code**

VelocityMamba is a compact code language model that augments a Mamba3-surrogate SSM backbone with a **Syntax-Directed Gate (SDG)**. The SDG uses *role embeddings* and an *EMA velocity signal* to adaptively modulate state updates at structurally important token positions (function definitions, loops, conditionals, etc.), achieving lower perplexity than LSTM, GRU, and Transformer baselines at comparable parameter counts.

---

## Results (MBPP, 3 seeds)

| Model                    | PPL μ±CI        | Best PPL | Val Acc | Role Acc | Params  |
|--------------------------|-----------------|----------|---------|----------|---------|
| B1-NoGate                | 26.52 ± 2.56    | 24.12    | 0.476   | —        | 473 K   |
| B2-Uniform               | 29.08 ± 7.25    | 23.25    | 0.469   | 0.397    | 482 K   |
| B3-Fixed                 | 29.06 ± 7.37    | 23.21    | 0.469   | 0.397    | 482 K   |
| B4-Static                | 29.02 ± 7.49    | 23.27    | 0.470   | 0.406    | 482 K   |
| **VelocityMamba-default**★ | **24.44 ± 2.33** | **22.67** | **0.497** | **0.473** | 524 K |
| VelocityMamba-best       | 25.26 ± 6.15    | 20.23    | 0.499   | 0.485    | 540 K   |
| LSTM                     | 41.67 ± 10.29   | 31.43    | 0.492   | —        | 601 K   |
| GRU                      | 42.94 ± 7.98    | 34.80    | 0.485   | —        | 522 K   |
| Transformer              | 84.68 ± 8.89    | 77.33    | 0.330   | —        | 517 K   |

Statistical significance (paired t-test, n=3):  
VelocityMamba-best beats **Transformer** (p=0.0006 ✓), **LSTM** (p=0.026 ✓), **GRU** (p=0.020 ✓).

---

## Project Structure

```
VelocityMamba/
│
├── data/
│   ├── __init__.py        # package re-exports
│   └── mbpp.py            # data loading, filtering, splits, role labelling, Vocabulary
│
├── models/
│   ├── __init__.py        # package re-exports
│   ├── base.py            # RMSNorm, BaseModel interface
│   ├── gates.py           # GateHead_NoGate / Uniform / Fixed / Static / SDG_v2
│   ├── mamba_block.py     # Mamba3SurrogateBlock + SyntaxGatedMamba3LM
│   └── baselines.py       # LSTMLanguageModel, GRULanguageModel, SmallTransformerLM
│
├── configs/
│   ├── default.yaml       # VelocityMamba-default (aux_lambda=0.05, role_dim=16)
│   ├── best.yaml          # VelocityMamba-best    (aux_lambda=0.20, role_dim=32)
│   └── ablation.yaml      # EXP-06 ablation grid (gate variants × settings × seeds)
│
├── train.py               # main training script (full sweep or single model)
├── evaluate.py            # evaluation script (PPL, accuracy, throughput)
├── ablate.py              # EXP-06 SDG component-isolation ablation runner
├── requirements.txt       # Python dependencies
└── notebook/              # original Kaggle notebook (reference only)
```

---

## Installation

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\activate           # Windows

# 2. Install PyTorch (CUDA build — adjust for your CUDA version)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Install remaining dependencies
pip install -r requirements.txt
```

---

## Quick Start

### Train VelocityMamba-default (single seed)

```bash
python train.py --model "VelocityMamba-default" --seeds 42
```

### Full 3-seed sweep (all models)

```bash
python train.py --seeds 7 42 123
```

Checkpoints are saved to `results/checkpoints/<model>/seed<N>_best.pt`.  
Training curves are saved to `results/logs/<model>/seed<N>.log`.

### Evaluate a checkpoint

```bash
python evaluate.py \
    --config configs/default.yaml \
    --checkpoint results/checkpoints/VelocityMamba-default/seed42_best.pt \
    --model velocity_mamba
```

Available `--model` values: `velocity_mamba`, `lstm`, `gru`, `transformer`.

### Run the ablation study (EXP-06)

```bash
python ablate.py configs/ablation.yaml
```

Results are written to `results/tables/ablation_results.csv`.

---

## Configuration Files

All hyper-parameters are stored in `configs/*.yaml`. The key fields are:

| Field          | Default | Description                                    |
|----------------|---------|------------------------------------------------|
| `d_model`      | 128     | Hidden dimension                               |
| `n_layers`     | 2       | Number of Mamba blocks                         |
| `d_state`      | 16      | SSM state dimension                            |
| `headdim`      | 32      | Per-head dimension inside the SSM              |
| `expand`       | 2       | Inner dimension multiplier (d_inner = expand × d_model) |
| `aux_lambda`   | 0.05    | Weight of the syntax-role classification loss  |
| `role_dim`     | 16      | Role embedding dimension in the gate head      |
| `label_smoothing` | 0.05 | Label-smoothing ε for the LM loss             |
| `epochs`       | 20      | Maximum training epochs                        |
| `base_lr`      | 3e-4    | Base learning rate (gate params get 3× this)   |
| `patience`     | 7       | Early-stopping patience (epochs without improvement) |
| `ema_decay`    | 0.995   | EMA decay for validation-time weight averaging |

---

## Reproducibility

| Asset | Location |
|-------|----------|
| Fixed random seeds | `train.py → SEEDS_PRIMARY = [7, 42, 123]` |
| Data split files | `results/splits/mbpp_train_ids_seed<N>.json` (auto-generated) |
| Training curves | `results/logs/<model>/seed<N>.log` |
| Best checkpoints | `results/checkpoints/<model>/seed<N>_best.pt` |
| Aggregate metrics | `results/tables/main_lm_results.csv` |
| Ablation metrics | `results/tables/ablation_results.csv` |

All experiments were run on a single NVIDIA Tesla T4 (15.6 GB VRAM) with `torch.bfloat16` + AMP.

---

## Architecture Overview

```
Input token_ids
      │
  Embedding (vocab × d_model)
      │
  ┌───┴─── [× n_layers] ────────────────────────────────────────┐
  │                                                              │
  │  ┌─ Syntax-Directed Gate (SDG) ─────────────────────────┐   │
  │  │  RoleMLP(h) → soft role probs → role embedding e_t   │   │
  │  │  Velocity:  δ_t = e_t − EMA(e_{<t})                  │   │
  │  │  gate_vec = σ( W[h ; e_t ; δ_t] )  ∈ (0,1)^{nheads} │   │
  │  └────────────────────────────────────────────────────────┘  │
  │                                                              │
  │  Mamba3-Surrogate SSM scan (gated state update):            │
  │    h_{t+1} = gate ⊙ (A h_t + B·x_t) + (1−gate) ⊙ h_t      │
  │                                                              │
  │  Syntax residual:  y += α · W_res(e_t)                      │
  └──────────────────────────────────────────────────────────────┘
      │
  RMSNorm → LM head (weight-tied)
      │
  logits (vocab)
```

**Loss:**  `L = L_LM + λ · L_aux`  
where `L_aux` is a cross-entropy classification loss on predicted syntax roles.

---

## Gate Variants (Ablation)

| ID | Gate type | Description |
|----|-----------|-------------|
| V0 | `none` | No gate — plain SSM |
| V1 | `content_only` | Gate from hidden state only |
| V2 | `static` | Learnable per-role scalar (B4-like) |
| V3 | `sdg_nod` | Role embedding, no velocity Δ |
| V4 | `velocity_only` | Velocity Δ, no static role emb |
| V5 | `sdg` (λ=0) | Full SDG, auxiliary loss disabled |
| V6 | `sdg` | **Full SDG — proposed method** |
| V7 | `frozen_emb` | Full SDG, role embeddings frozen |

---

## Citation

If you use this code, please cite:

```bibtex
@misc{velocitymamba2026,
  title   = {VelocityMamba: Syntax-Directed Gating for Code Language Models},
  author  = {MoMassEg},
  year    = {2026},
  url     = {https://github.com/MoMassEg/VelocityMamba}
}
```

---

## License

This project is released under the MIT License. The MBPP dataset is licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
