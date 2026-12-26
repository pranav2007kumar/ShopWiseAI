# Implemented SHAP and LIME explanations

Additional experiments are recorded in
`reports/extended-validation/EXTENDED_VALIDATION.md`: eight ABSA examples,
including six real unlabelled Amazon sentences, 40 LIME fits across five seeds,
eight SHAP explanations, and 14 authored mixed-feature probes. They expose
local explanation variability and substantial original-input LIME surrogate
residuals in some examples. Human Amazon accuracy remains pending labels.
The four initial demonstrations below remain preserved as original evidence.

Verified 14 October 2026. `src/explainability.py` implements both methods for
the corrected saved sentiment model (notebook 2 v3) and ABSA model (notebook
3 v3). Four actual CPU demonstrations use the recovered weights, with source
SHA-256 verification and strict restoration of all 104 tensors in each model.
No models were trained, no original notebook outputs were edited, and no
accuracy metrics changed.

| Demonstration | Explained prediction | SHAP maximum reconstruction error | LIME local R² |
|---|---|---:|---:|
| “The case fits perfectly and feels sturdy.” — overall | Positive | 0 | 0.859 |
| “The charger does not work and gets very hot.” — overall | Negative | 5.55e-17 | 0.844 |
| “The case fits perfectly, but the charger does not work.” — fixed aspect **case** | Negative | 2.78e-17 | 0.791 |
| Same mixed sentence — fixed aspect **charging** | Negative | 2.78e-17 | 0.798 |

The case result illustrates a weakness: a reader would normally interpret
“fits perfectly” as praise for the case, but this laptop-trained model predicts
negative. Its largest negative-class SHAP contributors include “not” and
“work” from the charger clause. This is evidence of local model behaviour
under the masking scheme, not a causal proof or a human-labelled accuracy test.
The example is retained rather than hidden.

## What the methods explain

Partition SHAP masks tokenizer-derived text features and reports hierarchical
Owen values in class-probability units. Baseline plus all token contributions
reconstructs each of the three class probabilities. The finite evaluation
budget is 128; the masking token is `[MASK]` and masks are not collapsed.
LIME uses 512 masked samples, position-specific words, 12 selected features
and seed 42. It reports local-regression coefficients, intercept, surrogate
prediction and R². R² is approximation fidelity, not classifier accuracy.

Both methods explain the original predicted class. For ABSA, the aspect term
is fixed throughout and only the sentence is perturbed. A positive contribution
supports the displayed class; if that class is negative, it supports a negative
prediction. SHAP and LIME weights are not interchangeable. Masking can create
unnatural input; attribution does not establish causality, correctness, customer
star ratings or model-wide performance. Product verdicts still use the existing
transparent rules over aspect counts.

## Files and reproduction

- `reports/explainability/ShopWiseAI-SHAP-LIME.html`: readable explanation report.
- `reports/explainability/explanations.json`: full attributions, model hashes,
  settings, class probabilities, reconstruction and surrogate checks.
- `reports/explainability/attributions.csv`: all SHAP token and LIME word weights.
- `reports/explainability/example-*-SHAP-LIME.png`: four visual comparisons.
- `scripts/explain_reviews.py`: compute new explanations, CPU supported.
- `tests/test_explainability.py`: six passing guards for class mapping, fixed
  aspect requirements, empty input and avoiding silent attribution truncation.

Install with `python -m pip install -r requirements-explainability.txt`.
Run `python scripts/explain_reviews.py` for the four demonstrations. For a new
sentence: `python scripts/explain_reviews.py --text "The charger does not work."`.
For an aspect explanation, add `--task absa --aspect charging`. Long inputs
exceeding the configured token budget are rejected; select a shorter sentence.

Sources: [Partition SHAP](https://shap.readthedocs.io/en/latest/generated/shap.PartitionExplainer.html),
[text masker](https://shap.readthedocs.io/en/latest/generated/shap.maskers.Text.html),
[LIME text](https://lime-ml.readthedocs.io/en/latest/lime.html#module-lime.lime_text).
