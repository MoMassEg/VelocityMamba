# Functional Code Generation — Zero Pass Rate Note

**Status:** All models score 0% on MBPP pass@{1,5,10}.

## Why pass@k = 0 for all models

Models in this study are trained at ~500 K parameters with a simple
character-level regex tokeniser on 957 MBPP snippets. At this scale,
the model can learn **local statistical patterns** in Python syntax
(hence improving perplexity) but cannot produce **semantically correct**
Python functions that pass unit tests.

The generated samples consist of:
- Incomplete token sequences (model never produces a valid function body)
- Syntactically invalid Python (missing colons, mismatched indentation)
- Code that is syntactically valid but logically incorrect

## Paper scope

The paper makes **no claim** about functional code generation.
Section 1 (Abstract, Introduction) and Section 5 (Evaluation) are scoped
to **next-token prediction perplexity on Python code**.

The table `results/latex_tables/table_functional_generation_final.tex`
is provided in the Appendix as a negative result / honest disclosure.

## Evidence

- `results/tables/mbpp_functional_passk_real.csv` — 0% across all 11 models
- All syntax_rate = 0.0 (no generated sample is even syntactically valid)
