# Corrected sentiment comparison: notebook 2 version 3

The public saved version 3 (kernel 356929287) completed successfully in
13,656.9 seconds: 3h 47m 37s on GPU T4 x2. All seven models have saved test
scores. The CSV and rounded JSON metrics agree. Original files and hashes are
preserved in `kaggle-original/notebook-2-v3/` and `notebook2_v3_validation.json`.

All three selected transformer checkpoints passed strict restoration:
DistilBERT 104 tensors with 2 legacy names normalized; BERT 201 tensors with
50 normalized; RoBERTa 201 tensors with 50 normalized. This resolves the
specific best-checkpoint restoration caveat for version 3. Version 2 results
remain historical; its metrics were not retroactively repaired.

| Model | Test accuracy | Test macro-F1 |
|---|---:|---:|
| RoBERTa-base | 88.07% | 0.7250 |
| BERT-base | 87.16% | 0.7112 |
| DistilBERT | 86.36% | 0.7029 |
| TF-IDF LogReg | 80.65% | 0.6296 |
| TF-IDF SVM | 84.49% | 0.6265 |
| RoBERTa Zero-Shot | 81.63% | 0.6003 |
| VADER | 76.86% | 0.4988 |

RoBERTa leads both metrics. All models use the same 60,000-review test set;
labels are derived from star ratings. Classical models train on 480,000
reviews; transformers train on a 100,000-review sample. This single run does
not establish statistical significance or a controlled equal-budget
architecture comparison. Neutral sentiment and domain transfer remain
limitations. Downloading scores is not an independent local reproduction.

Local version 3 sentiment weights recovered: **True**. The
recovery manifest preserves their pinned source and SHA-256 hashes. Notebook 3 version 3's
overall-sentiment error analysis and notebook 4 version 1's results also use
the earlier sentiment model. Preserve the corrected version 3 weights and
refresh those dependent results before presenting them as the corrected
pipeline. The ABSA model's own independent test evaluation remains valid;
it does not need retraining just because the sentiment model changed.
App work remains deferred.

Source: [Notebook 2](https://www.kaggle.com/code/pranavkumar2007/shop-wise-ai-2).
