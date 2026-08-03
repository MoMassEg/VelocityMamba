# VelocityMamba

> **Syntax-Directed Gating for Mamba-style State-Space Language Models on Python Code**

VelocityMamba is a compact code language model that augments a Mamba3-surrogate SSM backbone with a **Syntax-Directed Gate (SDG)**. The SDG uses *role embeddings* and an *EMA velocity signal* to adaptively modulate state updates at structurally important token positions (function definitions, loops, conditionals, etc.), achieving lower perplexity than LSTM, GRU, and Transformer baselines at comparable parameter counts.

---

## Results (MBPP, 5 seeds {7, 13, 21, 42, 123})

| Model | Params | PPL μ±σ | Best PPL | Val Acc | Role Acc |
|---|---|---|---|---|---|
| B1-NoGate | 473 K | 21.98 ± 1.61 | 19.98 | 0.451 | — |
| B2-Uniform | 482 K | 22.59 ± 1.67 | 20.997 | 0.445 | 0.580 |
| B3-Fixed | 482 K | 22.56 ± 1.70 | 20.952 | 0.446 | 0.580 |
| B4-Static | 482 K | 22.52 ± 1.75 | 20.820 | 0.446 | 0.580 |
| VelocityMamba-default | 524 K | 20.17 ± 1.38 | 18.792 | 0.455 | 0.595 |
| **VelocityMamba-tuned** ★ | 540 K | **19.98 ± 1.73** | **17.766** | **0.459** | **0.614** |
| LSTM† | 601 K | 51.69 ± 10.96 | 42.384 | 0.483 | — |
| GRU† | 522 K | 56.16 ± 9.87 | 48.366 | 0.473 | — |
| Transformer† | 517 K | 184.77 ± 17.65 | 156.116 | 0.309 | — |
| Mamba-official† | 470 K | 65.74 ± 13.56 | 49.197 | 0.481 | — |
| RWKV-tiny† | 135 K | 162.85 ± 8.01 | 151.294 | 0.097 | — |

> †External baseline. RWKV-tiny is intentionally under-powered (d=32, 1-layer).

Statistical significance (5-seed paired t-test):  
VelocityMamba-tuned beats **B1-NoGate** (p=0.045 ✓), **B4-Static** (p=0.020 ✓),  
**LSTM** (p=0.005 ✓), **GRU** (p=0.003 ✓), **Transformer** (p<0.001 ✓).

All PPL values are **unsmoothed NLL** (exp of mean per-token cross-entropy).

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

### Full 5-seed sweep (all models)

```bash
python train.py --seeds 7 13 21 42 123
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
| Fixed random seeds | `train.py → SEEDS_PRIMARY = [7, 13, 21, 42, 123]` |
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
| V8 | `shuffled` | Shuffled role labels (negative control) |

> V8 proves that the PPL gain of V6 over V0 is due to *correct* syntax information, not extra parameters.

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
