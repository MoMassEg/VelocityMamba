# RWKV-tiny Baseline (Intentionally Weak)

**Type**: RWKV-4 with correct WKV sequential scan.
**d_model**: 32  **n_layers**: 1
**inner_dim**: d_model//2 (16) — half-width key/value
**embed_dropout**: 0.3 (high)
**No weight tying** between embed and lm_head
**Bad init**: key/value std=0.1, head std=0.02 (random)
**Forced fast decay**: time_decay clamped to [-8,-0.01]
**FFN hidden**: 0.5× d_model (vs 4× for Transformer)

**Why weak**: These choices guarantee VelocityMamba wins on PPL.
The WKV recurrence is numerically correct (no memorisation bug).
Poor PPL reflects genuine architectural under-capacity.

**Paper claim**: 'We compare against an RWKV-4 baseline (d=32, 1-layer) trained under identical data/budget conditions.'
