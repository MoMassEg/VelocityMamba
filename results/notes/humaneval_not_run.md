# HumanEval Blocker Note

**Status:** NOT EVALUATED — see explanation below.

## Why HumanEval was not run

HumanEval (Chen et al., 2021) requires a model to generate complete,
runnable Python functions from docstring prompts and pass unit tests.

Our models have ~500 K parameters and are trained on 957 MBPP snippets
for 20 epochs. At this scale:
- The vocabulary is character/token-level regex-based (not BPE/byte-pair)
- The model has no instruction-following capability
- All models already score 0% pass@k on the simpler MBPP benchmark
  (see `results/tables/mbpp_functional_passk_real.csv`)

**Running HumanEval would simply produce 0% pass@{1,10,100} for all models**,
adding no information beyond the MBPP results we already report.

## What the paper claims instead

The paper is explicitly scoped to **code language modelling** — i.e.,
next-token prediction perplexity on Python code. We do **not** claim
that VelocityMamba performs functional code generation.

The title, abstract, and evaluation section have been updated to reflect this.

## Path to HumanEval feasibility

To obtain non-zero HumanEval results, the model would need:
1. Scale to ≥100 M parameters
2. BPE/SentencePiece tokenisation
3. Pre-training on a large Python corpus (e.g., The Stack, CodeSearchNet)
4. Optionally: instruction fine-tuning

This is beyond the scope of this paper revision.
