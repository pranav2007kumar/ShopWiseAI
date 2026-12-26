"""Build the consolidated report from pinned, downloaded result files."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
with (REPORTS / 'kaggle-original/notebook-2-v3/model_comparison.csv').open(newline='', encoding='utf-8') as handle:
    sentiment = [row for row in csv.DictReader(handle) if row['split'] == 'test']
with (REPORTS / 'kaggle-original/notebook-3-v3/absa_model_comparison.csv').open(newline='', encoding='utf-8') as handle:
    absa = list(csv.DictReader(handle))
product = json.loads((REPORTS / 'notebook4_v2_validation.json').read_text(encoding='utf-8'))
error = product['error_analysis']
assert len(sentiment) == 7 and len({r['model'] for r in sentiment}) == 7
assert len(absa) == 5 and product['validation_passed']
sentiment.sort(key=lambda row: float(row['macro_f1']), reverse=True)
absa.sort(key=lambda row: float(row['macro_f1']), reverse=True)
sentiment_table = '\n'.join(
    f"| {r['model']} | {100*float(r['accuracy']):.2f}% | {float(r['macro_f1']):.4f} | {float(r['f1_neutral']):.4f} | {float(r['latency_ms']):.4f} | {r['device']} |"
    for r in sentiment)
absa_table = '\n'.join(
    f"| {r['model']} | {100*float(r['accuracy']):.2f}% | {float(r['macro_f1']):.4f} |"
    for r in absa)
product_table = '\n'.join(
    f"| {label} | {product['verdict_counts'][label]} | {100*product['verdict_counts'][label]/product['products']:.0f}% |"
    for label in ['Recommended', 'Mixed', 'Avoid'])
report = f'''# ShopWiseAI: consolidated project results

Updated 2026-10-10. This report consolidates saved notebook 2 version 3,
notebook 3 version 3, and notebook 4 version 2 results. It does not claim new
training or a fully closed project. App development is excluded from scope.

## What the project does

ShopWiseAI turns customer reviews into overall sentiment, feature-level
sentiment, and a product summary. For example, “The case looks nice, but the
battery is terrible” can express praise for appearance and criticism of the
battery. The final product table combines many such mentions into reasons and
a Recommended, Mixed or Avoid label. These labels summarize review evidence;
they are not independently verified buying advice.

## Data and evaluation

Notebook 1 prepared 600,000 English reviews from 2,000 products. Training,
validation and test contain 480,000/60,000/60,000 reviews and 1,600/200/200
products respectively. Products do not overlap between partitions. Overall
sentiment labels are derived from ratings: 1–2 stars negative, 3 neutral,
4–5 positive. Thus reported accuracy means agreement with star-derived labels.

Classical sentiment models train on the full training partition; the
transformers use a 100,000-review training sample. The comparison uses the
same 60,000-review test set, but training budgets differ. Always predicting
positive gives 79.08% accuracy, so macro-F1, which gives each class equal
weight, is needed alongside accuracy.

Aspect-based sentiment uses SemEval laptop gold labels. After excluding
conflict labels, there are 2,313 sentence/aspect examples. The corrected
sentence-grouped split has 1,629 training, 330 validation and 354 test rows,
with no normalized sentence shared between partitions. Validation selects
checkpoints; the independent test partition supplies the comparison scores.

## Overall sentiment: recorded test comparison

| Model | Accuracy | Macro-F1 | Neutral F1 | Batched ms/review | Device |
|---|---:|---:|---:|---:|---|
{sentiment_table}

RoBERTa has the highest recorded accuracy and macro-F1. BERT has better
macro-F1 than DistilBERT despite lower accuracy. DistilBERT offers lower
recorded batched inference time than the larger fine-tuned transformers.
Neutral sentiment remains the weakest class. CPU/GPU throughput values are
not a controlled hardware comparison or single-review latency measurements.
The off-the-shelf Twitter RoBERTa row is a reference model without fine-tuning
on this review dataset.

**Checkpoint repair verified:** corrected notebook 2 version 3 completed with
strict restoration audits for DistilBERT (104 tensors), BERT (201) and RoBERTa
(201). Legacy LayerNorm names were normalized before loading. This resolves
the specific restoration caveat in version 3. Earlier version 2 scores remain
archived; they were not retroactively repaired. Equal training budgets,
multiple seeds and statistical significance are still not established.

## Aspect-based sentiment: independent test comparison

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
{absa_table}

RoBERTa leads on this split. DistilBERT improves over the aspect-aware SVM;
BERT and DistilBERT are close. The small single test partition does not
establish statistical significance. VADER is a sentence-level reference and
does not receive aspect-specific input. All three transformer checkpoint
audits passed strict restoration. These scores measure laptop-domain ABSA,
not Amazon aspect accuracy. Earlier ABSA scores used a different split with
sentence overlap and must not be presented as directly comparable.

Only the final DistilBERT ABSA model was retained for downstream inference;
BERT and RoBERTa benchmark weights were deliberately freed. Notebook 4 uses
the saved DistilBERT sentiment and ABSA models, even though RoBERTa leads the
comparison tables.

## Error analysis

The corrected refresh uses verified notebook 2 version 3 weights. On a
10,000-review Amazon test sample,
DistilBERT and logistic regression are
both correct on {error['both_correct']:,} reviews. Only DistilBERT is correct on
{error['only_distilbert']:,}; only logistic regression on {error['only_baseline']:,};
both are wrong on {error['both_wrong']:,}. For {error['negation_reviews']:,} reviews
containing negation, DistilBERT accuracy is
{100*error['distilbert_acc_with_negation']:.2f}% versus
{100*error['baseline_acc_with_negation']:.2f}% for logistic regression.
This is an observational slice using star-derived labels, not a causal
experiment. Exported predictions and the original seed-42 sample were checked
locally; agreement counts and negation slice accuracies reproduce.

## Product outputs: notebook 4

These validated version 2 product outputs use corrected version 3 sentiment
weights and notebook 3 version 3 ABSA weights. Model and audit hashes match
the pinned sources. Refreshed full-test sentiment scores exactly match
notebook 2 version 3: 86.36% accuracy and 0.7029 macro-F1.

The saved run completed in {product['saved_run_seconds']} seconds and processed all 60,000 test reviews
for 200 products, with 300 reviews per product. It exported {product['aspect_mentions']:,}
sentence/aspect mentions across {product['aspect_rows']:,} product/aspect rows.

| Verdict | Products | Share |
|---|---:|---:|
{product_table}

Both exports were downloaded and validated. Product IDs exactly match the
original test products. Nonnegative integer counts, mention totals, product
scores, verdict bands, evidence-volume confidence bands and mean stars all
passed recomputation checks. Files are `data/processed/notebook-4-v2/product_verdicts_test.csv`
and `data/processed/notebook-4-v2/product_aspect_summary_test.csv`.

The score is the mention-weighted positive-minus-negative share. Scores at
least 0.25 are Recommended; scores below -0.10 are Avoid; the remainder are
Mixed. Aspect discovery uses keywords and these thresholds are hand-selected.
Confidence describes mention volume, not a calibrated probability.

### Estimated aspect ratings

The reader-facing results also include a derived 1–5 rating for each
product/aspect pair: `(negative + 3 * neutral + 5 * positive) / mentions`.
This assigns negative sentiment 1, neutral 3 and positive 5. The linear scale
is an explanatory conversion of predicted sentiment counts, not a calibrated
customer feature-star rating. It does not change model accuracy or verdicts.
Missing aspects receive no rating. Show mention counts alongside scores;
multiple mentions can come from the same review. Evidence volume is High at
30+ mentions, Medium at 10–29 and Low at 1–9.

Spearman correlation between verdict score and mean product stars is
{product['spearman_score_mean_stars']:.4f}. This suggests agreement with ratings;
it is not recommendation accuracy. Ratings also supplied the overall
sentiment training labels, so they are not independent decision ground truth.

## SHAP and LIME model attribution

Both methods are now implemented for the saved DistilBERT sentiment and ABSA
models. Four real CPU demonstration explanations verify model hashes and
strict weight restoration. Partition SHAP reconstructs the three predicted
class probabilities; LIME's local surrogate R-squared ranges from 0.791 to
0.859. For ABSA, the aspect stays fixed while the sentence is perturbed.
These are local explanations, not accuracy or causal validation. The mixed
case/charger example exposes a likely cross-aspect mistake, retained in the
report. Existing test scores and product verdict rules are unchanged. See
`reports/EXPLAINABILITY_RESULTS.md` and `reports/explainability/` for evidence.

## Are the results good?

The project demonstrates useful model improvements and a complete path from
reviews to saved product summaries. The corrected ABSA split and strict
checkpoint audits strengthen that evaluation. The main weaknesses are neutral
sentiment, unverified Amazon aspect transfer, keyword aspect coverage, fixed
verdict thresholds and incomplete independent Amazon aspect evaluation.
The results support a research prototype with explicit limitations, not a
claim of reliable purchasing advice or universally superior models.

## Remaining non-app work, in order

1. Update the final presentation from this consolidated report and include
   the limitations. Freeze the deliverable bundle and artifact provenance.

The latest final model files have now been preserved locally under
`models/notebook-2-v3/distilbert-sentiment` and
`models/notebook-3-v3/distilbert-absa`. Recovery provenance is in
`reports/kaggle-original/latest_model_recovery.json`. Earlier model folders
are in the sibling cleanup archive. The version 3 saved-run audits establish the checkpoint
repair; local loading checks do not independently reproduce the full
60,000-review transformer score.

App development is excluded from this project. Independent Amazon annotation
is outside the current requested work; the prepared pilot is optional future work.
Human recommendation evaluation remains an optional follow-up study. Neither
Amazon aspect accuracy nor recommendation accuracy has been established.

## Evidence and provenance

- [Notebook 1](https://www.kaggle.com/code/pranavkumar2007/shopwise-ai-1): version 1 data.
- [Notebook 2](https://www.kaggle.com/code/pranavkumar2007/shop-wise-ai-2): version 3 corrected sentiment comparisons.
- [Notebook 3](https://www.kaggle.com/code/pranavkumar2007/shopwise-ai-3): version 3 corrected ABSA comparisons.
- [Notebook 4](https://www.kaggle.com/code/pranavkumar2007/shop-wiseai-4): version 2 corrected product exports and error analysis.
- Local evidence: `review_split_validation.json`, `notebook3_validation.json`,
  `notebook4_v2_validation.json`, pinned original metrics in `kaggle-original/`,
  and the detailed version-specific result reports in this directory.
'''
extended_path = REPORTS/'extended-validation/validation.json'
if extended_path.exists():
    extended = json.loads(extended_path.read_text())
    assert extended['checks_passed']
    detail = json.loads((REPORTS/'extended-validation/stability_results.json').read_text())
    overlaps = [r['stability']['mean_top5_jaccard'] for r in detail['examples']]
    section = f'''## Extended Amazon validation and explanation experiments

Prepared 200 blinded real Amazon sentence/aspect pairs across 12 features.
Independent human labels are pending: these items do not yet establish Amazon
aspect accuracy. A portable form saves progress and exports labels for scoring.
The short-sentence, feature-balanced pilot is not prevalence-weighted.

Fourteen authored probes investigate cross-feature behaviour. The praised case
is positive in isolation, but negative when a charger complaint is added;
reversing the clause order retains this error. The battery/screen probe also
exposes a transferred-feature weakness. These are designed behavioural tests,
not a representative benchmark or a validated repair.

Eight ABSA explanations (two authored probes, six unlabelled Amazon sentences)
were computed with five LIME seeds each and one Partition SHAP explanation per
example. All 40 LIME fits and eight SHAP reconstruction checks passed technical
reconciliation. Mean top-five Jaccard ranges from {min(overlaps):.3f} to
{max(overlaps):.3f}; surrogate fit and signed coefficient variation are reported
separately. Explanation consistency does not imply prediction correctness.
Models, original scores and product verdict rules remain unchanged.
See `reports/extended-validation/EXTENDED_VALIDATION.md` and Part C of the
merged notebook 4 for full results and limitations. It preserves separately
executed sections rather than claiming a fresh single-kernel run.

'''
    report = report.replace('## Are the results good?',section+'## Are the results good?')
(REPORTS / 'FINAL_PROJECT_REPORT.md').write_text(report, encoding='utf-8')
print('Created reports/FINAL_PROJECT_REPORT.md from 7 sentiment and 5 ABSA test results.')
