# Corrected ABSA comparison: notebook 3 version 3

**Recovery update:** The saved version 3 ABSA model is now preserved in
`models/notebook-3-v3/distilbert-absa`. It passes strict offline loading and
reproduces the saved 354-row test accuracy and macro-F1 on CPU. Notebook 4 has
also completed; the next-run instructions below are historical.

Verified on 2026-10-10. The public saved run completed successfully in 334
seconds (5m 34s). Downloaded metrics, comparison CSV, checkpoint audits and
three split CSVs are in `reports/kaggle-original/notebook-3-v3/`.

The downloaded data has 1,629 training, 330 validation and 354 test aspect
rows. Normalized sentences have zero overlap between any two partitions.
Validation selects checkpoints; these scores use the independent test set.
All three checkpoint audits report strict restoration, with 104/201/201
tensor keys and legacy LayerNorm names normalized. See
`reports/notebook3_validation.json` for verification and file hashes.

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| RoBERTa-base ABSA | **78.81%** | **0.7748** |
| BERT-base ABSA | 73.45% | 0.7193 |
| DistilBERT ABSA | 72.88% | 0.7160 |
| Aspect-aware TF-IDF + SVM | 70.06% | 0.6586 |
| Sentence-level VADER | 62.43% | 0.5918 |

RoBERTa has the highest measured ABSA scores on this split. DistilBERT improves
macro-F1 over the classical SVM, while BERT and DistilBERT are close; no statistical
significance claim is established by this single small test partition. VADER
does not receive aspect-specific input, so it is a sentence-level reference.
The saved final inference model is DistilBERT; BERT and RoBERTa benchmark weights
were deliberately freed by the notebook. Scores do not imply those models are
available for downstream notebook 4.

This is SemEval laptop aspect accuracy, not Amazon aspect accuracy. The old
75.79% result used a different validation split with sentence overlap and is
not directly comparable. The new protocol and restored checkpoints provide a
more defensible evaluation; a lower score does not demonstrate a regression.

The separate overall-sentiment error analysis uses notebook 2's saved DistilBERT
on 10,000 Amazon test reviews: both models correct 7,626; only DistilBERT correct
1,007; only logistic regression correct 443; both wrong 924. On 3,193 reviews
containing negation, accuracy is 77.29% versus 69.93%. This is an observational
slice using star-derived labels, not a causal test or an Amazon ABSA benchmark.
Notebook 2's earlier best-checkpoint caveat remains attached to that model.

Next: run `kaggle-ready/ShopWiseAI-4-ProductResults.ipynb` with notebook 1 version
1, notebook 2 version 2 and notebook 3 version 3 as inputs. It generates
`product_verdicts_test.csv` and `product_aspect_summary_test.csv` for 200 test
products. No new model training is needed. Product verdicts use rules and have
not been validated against human purchase recommendations. App work is deferred.

Source: [Notebook 3](https://www.kaggle.com/code/pranavkumar2007/shopwise-ai-3).
