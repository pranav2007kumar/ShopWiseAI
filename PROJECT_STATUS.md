# ShopWiseAI — current research status

Updated 16 October 2026. App development is excluded from this project.

Completed:

- Validated 600,000 Amazon reviews with product-disjoint splits.
- Compared seven overall sentiment models on the held-out test set.
  RoBERTa: 88.07% accuracy / 0.7250 macro F1; retained DistilBERT:
  86.36% / 0.7029. Notebook 2 v3 checkpoint audits passed.
- Compared five ABSA models on a sentence-grouped SemEval laptop test set.
  RoBERTa: 78.81% / 0.7748; retained DistilBERT: 72.88% / 0.7160.
- Verified notebook 4 v2 outputs for all 200 test products: 52 Recommended,
  136 Mixed and 12 Avoid. These are rules, not validated buying advice.
- Derived estimated 1–5 feature ratings for 1,958 product/aspect pairs.
- Implemented SHAP/LIME, preserving the original demonstration evidence.
- Investigated 14 authored mixed-feature probes and exposed feature confusion.
- Tested eight ABSA explanations: 40 LIME fits across five seeds and eight
  SHAP checks. Some LIME approximations differ substantially from the model.
- Prepared 200 blinded Amazon sentence/aspect pairs and an offline label form.
- Saved four presentation notebooks, current results, literature comparison and
  professional architecture diagram in the teacher review package in results/.
- Archived obsolete files outside the project; preservation checks are recorded
  in reports/cleanup_verification.json.

Remaining:

1. Finish presentation/submission formatting if required by the course.

Independent human annotation is outside the current requested work. Amazon
feature accuracy remains unmeasured and this limitation stays disclosed.

Start with README.md and results/START_HERE.md. Older work is recoverable from
ShopWiseAI-cleanup-archive-2026-10-16 beside this project.

Notebook organisation: former notebooks 4, 5 and 6 are merged into
results/notebooks/ShopWiseAI-4-Results-and-explainability-executed.ipynb.
All 31 source output blocks and 8 plots are preserved. Original files are
in the sibling recovery archive. The AI-annotation pilot is excluded at the
user's request and is not part of the active project or review package.
