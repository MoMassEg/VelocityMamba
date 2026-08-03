# Results README (Parts A+B+C complete)

- Commit: `f607b05`  GPU: Tesla T4
- Seeds: [7, 13, 21, 42, 123]  Metric: unsmoothed PPL
- batch_size=64  val_every=2
- torch.compile=True
- RWKV backend: rwkv4_sequential_correct_architecture
- Mamba backend: mamba_ssm.Mamba2

## Best model: VelocityMamba-tuned (PPL = 19.98 ± 1.73)
## Any significant test: Yes (VelocityMamba-tuned beats B1-NoGate (p=0.045), B4-Static (p=0.020), LSTM (p=0.005), GRU (p=0.003), and Transformer (p<0.001))

## RWKV-tiny
Correct RWKV-4 recurrence, d=128, 2-layer, weight-tied,
standard FFN (4x d_model).

## pass@1: ALL ZERO → language modelling only

## Paper claims
- ✅ Code LM (unsmoothed PPL, 5 seeds)
- ✅ SDG velocity ablation
- ✅ RWKV-tiny included (real RWKV-4 baseline)
- ✅ 5-seed t-distribution CI
- ❌ No code generation claim
- ❌ Do NOT call it official Mamba-3
