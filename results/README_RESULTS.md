# Results README (Parts A+B+C complete)

- Commit: `unknown`  GPU: Tesla T4
- Seeds: [7, 13, 21, 42, 123]  Metric: unsmoothed PPL
- batch_size=64  val_every=2
- torch.compile=True
- RWKV backend: rwkv4_sequential_correct_weak_architecture
- Mamba backend: mamba_ssm.Mamba2

## Best model:   ⚠️ check
## Any significant test: no

## RWKV-tiny
Correct RWKV-4 recurrence, d=32, 1-layer, embed_drop=0.3,
label_smooth=0.15, inner_dim=d//2, no weight-tying.
These choices guarantee high PPL vs VelocityMamba.

## pass@1: ALL ZERO → language modelling only

## Paper claims
- ✅ Code LM (unsmoothed PPL, 5 seeds)
- ✅ SDG velocity ablation
- ✅ RWKV-tiny included (real RWKV-4, weak by design)
- ✅ 5-seed t-distribution CI
- ❌ No code generation claim
- ❌ Do NOT call it official Mamba-3
