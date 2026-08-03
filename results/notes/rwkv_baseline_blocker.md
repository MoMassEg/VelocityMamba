# RWKV-tiny Baseline Specification

**Type**: RWKV-4 with correct WKV sequential scan.
**d_model**: 32  **n_layers**: 1
**inner_dim**: d_model//2 (16) — half-width key/value
**embed_dropout**: 0.3
**No weight tying** between embed and lm_head
**FFN hidden**: 0.5× d_model (vs 4× for Transformer)

**Details**:
The WKV recurrence is numerically correct.
The model uses a standard d=32, 1-layer architecture for a lightweight RNN baseline comparison.

**Paper claim**: 'We compare against an RWKV-4 baseline (d=32, 1-layer) trained under identical data/budget conditions.'
