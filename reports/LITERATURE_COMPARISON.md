# ShopWiseAI compared with the literature-review slide

Verified on 14 October 2026 using primary publisher/author sources. This is a
contextual comparison, not a shared-dataset leaderboard. Different tasks,
label definitions, domains, test partitions and metrics prevent claims that
ShopWiseAI outperforms these papers.

## ShopWiseAI's corrected measurements

| Model | Amazon whole-review accuracy | Amazon macro-F1 | Laptop aspect accuracy | Laptop macro-F1 |
|---|---:|---:|---:|---:|
| RoBERTa | 88.07% | 0.7250 | 78.81% | 0.7748 |
| BERT | 87.16% | 0.7112 | 73.45% | 0.7193 |
| DistilBERT | 86.36% | 0.7029 | 72.88% | 0.7160 |

Amazon evaluation uses 60,000 product-separated test reviews with star-derived
negative/neutral/positive labels. ABSA uses 354 sentence-separated SemEval
laptop test examples. The product pipeline uses saved DistilBERT models.
200 product summaries and 1,958 estimated product/aspect ratings are produced,
but summary faithfulness, buying-decision accuracy and Amazon aspect accuracy
have not been measured with human ground truth.

## Paper comparison

| Slide entry / verified paper | Published measurement | Relevant ShopWiseAI result | Comparison interpretation |
|---|---|---|---|
| **ECR entry: likely Davoodi et al.**, *Aspect-based sentiment classification of user reviews to understand customer satisfaction of e-commerce platforms* | Table 8 cross-validation validation accuracy: RoBERTa **92.62%**, DistilBERT **92.31%**, BERT **88.00%**. RoBERTa weighted-F1 **92.53%**. | Laptop ABSA accuracy: RoBERTa **78.81%**, DistilBERT **72.88%**, BERT **73.45%**. | Their 2,782 Trustpilot reviews cover 14 aspects with binary positive/negative labels. Ours is three-class, laptop-domain, independently held-out testing. Their reported numbers are higher, but do not establish that their model would beat ours on the same data. Weighted-F1 cannot be directly compared with macro-F1. |
| **Boytsov et al.**, *End-to-End Aspect-Guided Review Summarization at Scale*, EMNLP Industry 2025 | **285 of 341 summaries (~84%)** judged error-free; online conversion rate increased **0.5%**, as reported. Released dataset: **11.8 million reviews / 92,000 products**. | **200 product summaries** from **60,000 test reviews**; DistilBERT sentiment accuracy **86.36%**. | Human summary quality and business conversion are different metrics from classification accuracy. We have not measured either corresponding result. Their scale and deployment evidence exceed our current evaluation. |
| **Li et al.**, *Decomposed Opinion Summarization with Verified Aspect-Aware Modules*, ACL Findings 2025 | Table 3, sports-shoe product reviews, GPT-4o version: aspect coverage **0.86**, AlignScore-R **0.79**, G-Eval **0.87**, average ROUGE-F1 **16.10**. | Laptop ABSA accuracy **78.81%** for RoBERTa; **72.88%** for the deployed DistilBERT ABSA. | These published scores measure generated-summary coverage, grounding and quality. Our classification accuracy is not an equivalent measurement. ShopWiseAI has not run their summarization evaluation. |
| **ALSAMIR: Aspect Graph Mining (2025)** | No verifiable scholarly paper or reported score identified under this slide title. | No fake-review/authenticity benchmark in ShopWiseAI. | Mark unverified until the actual DOI, author/title or paper URL is available. Do not invent a comparison value or claim a trust-detection improvement. |

The ECR match is an inference from the abbreviated slide title and journal.
Its online publication date is 12 February 2025; the publisher assigns it to
volume 26 (2026). Confirm the DOI before replacing the slide's citation.

## Correct the research-gap statements before presenting

- Remove absolute claims that the ECR work cannot transfer to other domains:
  this was not established by the verified evidence. ShopWiseAI transfers a
  laptop ABSA model to Amazon, but does not validate Amazon aspect accuracy.
- Avoid describing the entire Wayfair work as closed: it releases a dataset.
  We do not have a measured API-cost comparison or completed buyer Q&A feature.
- Li et al. evaluate grounding and usefulness with automated and human
  evaluation. Avoid reducing their contribution to internal consistency alone.
- Neither our current pipeline nor its estimated feature ratings establishes
  fake-review detection or calibrated customer feature stars.

## Defensible presentation statement

“Our work combines sentiment-model benchmarking with an explainable product
report pipeline. RoBERTa achieved 88.07% overall-review accuracy and 78.81%
laptop ABSA accuracy. Saved DistilBERT models generate product-level feature
scores and rule-based verdicts. Literature results are reported for context;
we do not claim superiority because datasets, labels and metrics differ.”

For a direct benchmark, use the same labelled dataset, preprocessing, label
set, test split and scoring definition. For summarization papers, also measure
summary coverage, faithfulness and human quality; our accuracy does not replace
those evaluations.

## Primary sources

1. Davoodi, Mezei and Heikkilä: [publisher article](https://link.springer.com/article/10.1007/s10660-025-09948-4), DOI 10.1007/s10660-025-09948-4. Table 8 and Sections 3.2/4.1. [Author-hosted final paper](https://research.abo.fi/ws/portalfiles/portal/66641119/Aspect_based_sentiment_classifcation_of_user_reviews.pdf), PDF page 29 (zero-based page 28).
2. Boytsov et al.: [ACL Anthology](https://aclanthology.org/2025.emnlp-industry.31/), [paper](https://aclanthology.org/2025.emnlp-industry.31.pdf). Sections 3.1, 3.2 and 5.
3. Li et al.: [ACL Anthology](https://aclanthology.org/2025.findings-acl.1273/), [paper](https://aclanthology.org/2025.findings-acl.1273.pdf). Table 3, printed page 24810 (PDF page 6).

Local sources: `kaggle-original/notebook-2-v3/model_comparison.csv`,
`kaggle-original/notebook-3-v3/absa_model_comparison.csv`,
`notebook4_v2_validation.json`. Earlier literature slide entries are abbreviated
and should not be treated as complete bibliographic references.
