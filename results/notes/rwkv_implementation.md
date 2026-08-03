# RWKV-tiny Baseline Specification

**Type**: RWKV-4 with correct WKV sequential scan.
**d_model**: 128  **n_layers**: 2
**inner_dim**: d_model (128)
**embed_dropout**: 0.1
**Weight tying**: Yes, between embed and lm_head
**FFN hidden**: 4× d_model (standard FFN ratio)

**Details**:
The WKV recurrence is numerically correct.
The model uses a standard d=128, 2-layer architecture for a fair comparison baseline.

**Paper claim**: 'We compare against an RWKV-4 baseline (d=128, 2-layer) trained under identical data/budget conditions.'
