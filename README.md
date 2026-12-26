# ShopWiseAI

<div align="center">

**Turn raw customer reviews into transparent sentiment, aspect-level ratings, product verdicts, and SHAP/LIME explanations.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/XAI-SHAP-6C47FF?style=for-the-badge)](https://shap.readthedocs.io)
[![LIME](https://img.shields.io/badge/XAI-LIME-2D3748?style=for-the-badge)](https://github.com/marcotcr/lime)

</div>

---

## 🎯 Overview

ShopWiseAI is a research framework for explainable product review analysis. Instead of reducing thousands of opinions to a single average star score, it decomposes reviews into:
- **Overall Sentiment Classification**: Benchmarking classical (VADER, TF-IDF + LogReg/SVM) and fine-tuned transformer models (DistilBERT, BERT, RoBERTa) on 600,000 Amazon reviews with product-disjoint splits.
- **Aspect-Based Sentiment Analysis (ABSA)**: Leak-free sentence-grouped evaluation on SemEval laptop gold labels across classical and transformer architectures.
- **Estimated Feature Ratings & Verdicts**: Converting predicted aspect sentiment counts into 1–5 feature ratings and deterministic product verdicts (`Recommended`, `Mixed`, `Avoid`).
- **Explainability & Diagnostics**: SHAP and LIME attributions, mixed-aspect probes, LIME seed-stability analysis, and an offline human-annotation pilot form.

> **No app is planned or included.** This repository contains the research codebase, executed notebooks, benchmark tables, graphs, and reports.

---

## ✅ What ShopWiseAI Does

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                           SHOPWISEAI PIPELINE                              │
│                                                                            │
│   Raw Customer Reviews (600,000 Amazon  +  2,313 SemEval Laptop)           │
│           │                                                                │
│           ▼                                                                │
│   ┌───────────────────┐    ┌────────────────────┐    ┌──────────────────┐  │
│   │  Split Validation │───▶│  Overall Sentiment │───▶│  ABSA Aspect     │  │
│   │  (Product/Sent.   │    │  (VADER, TF-IDF,   │    │  Extraction &    │  │
│   │   Disjoint)       │    │   BERT/RoBERTa)    │    │  Polarity        │  │
│   └───────────────────┘    └────────────────────┘    └────────┬─────────┘  │
│                                                               │            │
│           ┌───────────────────────────────────────────────────┘            │
│           ▼                                                                │
│   ┌───────────────────┐    ┌────────────────────┐    ┌──────────────────┐  │
│   │  1–5 Feature      │    │  Product Verdicts  │    │  SHAP & LIME     │  │
│   │  Rating Estimates │    │  (Rec / Mixed /    │    │  Attributions &  │  │
│   │  (1,958 pairs)    │    │   Avoid Rules)     │    │  Stability Tests │  │
│   └───────────────────┘    └────────────────────┘    └──────────────────┘  │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 🏛️ System Architecture

### End-to-End Research & Explainability Architecture

```mermaid
graph TD
    Amazon([🛒 Amazon Reviews<br/>600,000 English Reviews]) --> Split1[Product-Disjoint Split<br/>480k Train / 60k Val / 60k Test]
    SemEval([💻 SemEval Laptop<br/>2,313 Gold ABSA Pairs]) --> Split2[Sentence-Grouped Split<br/>1,629 Train / 330 Val / 354 Test]

    subgraph "Data & Validation Layer"
        Split1 --> ValCheck[Split Integrity & Schema Checks<br/>src/data_validation.py]
        Split2 --> ValCheck
    end

    subgraph "Model Benchmarking Layer"
        ValCheck --> SentModels[Overall Sentiment Models<br/>VADER · TF-IDF LogReg/SVM<br/>DistilBERT · BERT · RoBERTa]
        ValCheck --> ABSAModels[Aspect Sentiment Models<br/>VADER · Aspect TF-IDF SVM<br/>DistilBERT · BERT · RoBERTa]
        SentModels --> Audit[Strict Checkpoint Audits<br/>src/checkpoints.py]
        ABSAModels --> Audit
    end

    subgraph "Downstream Product Pipeline"
        Audit --> RetSent[Retained DistilBERT Sentiment<br/>86.36% Acc · 0.7029 Macro-F1]
        Audit --> RetABSA[Retained DistilBERT ABSA<br/>72.88% Acc · 0.7160 Macro-F1]
        RetSent --> Agg[Aggregation Engine<br/>78,968 Aspect Mentions]
        RetABSA --> Agg
        Agg --> Ratings[Estimated 1–5 Feature Ratings<br/>1,958 Product/Aspect Pairs]
        Agg --> Verdicts[Rule-Based Verdicts<br/>52 Rec · 136 Mixed · 12 Avoid]
    end

    subgraph "Explainability & Diagnostics"
        RetSent --> XAI[SHAP & LIME Engine<br/>src/explainability.py]
        RetABSA --> XAI
        XAI --> Probes[14 Mixed-Aspect Probes<br/>& Cross-Aspect Confusion]
        XAI --> Stability[LIME Seed Stability<br/>40 Fits · 5 Seeds]
    end

    Ratings --> Outputs[(outputs/<br/>Notebooks · Tables · Graphs · Reports)]
    Verdicts --> Outputs
    Probes --> Outputs
    Stability --> Outputs
```

### How a Review Is Analyzed

```text
Input Review: "The case looks great, but the battery dies in two hours."
        │
        ├─▶ Overall Sentiment Model (DistilBERT)
        │         └─▶ Polarity probabilities (Negative / Neutral / Positive)
        │
        ├─▶ Aspect Matcher + ABSA Model (DistilBERT-ABSA)
        │         ├─▶ Aspect: "case"    → Positive
        │         └─▶ Aspect: "battery" → Negative
        │
        ├─▶ Product Aggregation & Verdict Rules
        │         └─▶ 1–5 estimated aspect ratings + Recommended / Mixed / Avoid
        │
        └─▶ Explainability Engine (SHAP & LIME)
                  └─▶ Token-level attribution plot + stability diagnostics
```

---

## 📁 Project Structure

```text
ShopWiseAI/
├── src/                                    # Core research Python modules
│   ├── aspects.py                          # Aspect extraction and matching helpers
│   ├── checkpoints.py                      # Strict Hugging Face checkpoint auditing
│   ├── data_validation.py                  # Split integrity and schema validation
│   ├── evaluation.py                       # Classification and ABSA metric utilities
│   ├── explainability.py                   # SHAP and LIME explanation wrappers
│   └── verdict.py                          # Product-level verdict scoring rules
├── scripts/                                # Validation, reporting, and XAI scripts
│   ├── check_project.py                    # Verify local artifacts and notebooks
│   ├── explain_reviews.py                  # Generate SHAP/LIME review explanations
│   ├── evaluate_human_aspects.py           # Score offline human aspect labels
│   ├── derive_aspect_ratings.py            # Compute estimated 1–5 feature ratings
│   ├── extend_validation.py                # Mixed-aspect probes & stability checks
│   ├── validate_data.py                    # Dataset split validation
│   ├── validate_notebook2_v3.py            # Sentiment run validation
│   ├── validate_notebook4_outputs.py       # Product export validation
│   └── verify_latest_models.py             # Checkpoint hash & restoration checks
├── tests/                                  # Unit tests and offline form checks
│   ├── run_all_tests.py                    # Full test runner
│   └── test_*.py                           # Module-level verification suites
├── data/
│   └── processed/                          # Processed splits and notebook exports
│       ├── absa_train.csv                  # SemEval laptop training split
│       ├── reviews_val.csv                 # Amazon validation split (60,000 rows)
│       ├── reviews_test.csv                # Amazon test split (60,000 rows)
│       └── notebook-4-v2/                  # Product verdicts and error analysis
├── models/                                 # Saved DistilBERT configs & tokenizers
│   ├── notebook-2-v3/distilbert-sentiment/ # Sentiment model metadata
│   └── notebook-3-v3/distilbert-absa/      # ABSA model metadata
├── outputs/                                # Curated research outputs
│   ├── notebooks/                          # 4 executed Kaggle/analysis notebooks
│   ├── results/                            # Metrics JSONs, HTML overview & predictions
│   ├── tables/                             # Comparison CSVs and Excel workbook
│   ├── visualizations/                     # Graphs, benchmark charts & XAI plots
│   ├── explainability/                     # SHAP/LIME attributions & HTML viewer
│   ├── extended-validation/                # Stability tests, diagnostics & label form
│   └── paper/                              # Final PDF report and Overleaf LaTeX source
├── reports/                                # Consolidated markdown reports & provenance
│   ├── FINAL_PROJECT_REPORT.md             # Full consolidated research report
│   ├── LITERATURE_COMPARISON.md            # Comparison with published work
│   ├── EXPLAINABILITY_RESULTS.md           # SHAP/LIME findings and caveats
│   ├── NOTEBOOK_2_VERSION_3_RESULTS.md     # Sentiment benchmark details
│   ├── NOTEBOOK_3_VERSION_3_RESULTS.md     # ABSA benchmark details
│   └── kaggle-original/                    # Original Kaggle run audit records
├── .runtime-xai/                           # Local LIME dependency for XAI scripts
├── PROJECT_STATUS.md                       # Current completion & limitation summary
├── requirements.txt                        # Core analysis dependencies
├── requirements-models.txt                 # Model inference dependencies
└── requirements-explainability.txt         # Full explainability dependencies
```

> **Note:** Three files exceeding GitHub's 100 MB limit are excluded via `.gitignore`: `data/processed/reviews_train.csv` (382 MB) and the two `model.safetensors` weights (`distilbert-sentiment` and `distilbert-absa`, 255 MB each). All saved outputs, executed notebooks, tables, graphs, and reports are included in `outputs/` and `reports/`.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.13 (or 3.10+ compatible environment)
- GPU recommended only if re-running transformer training or inference locally
- Saved results, notebooks, tables, and graphs can be explored without training or a GPU

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/pranav2007kumar/ShopWiseAI.git
cd ShopWiseAI
```

2. **Install dependencies**
```bash
# Core analysis only
pip install -r requirements.txt

# Including PyTorch & Transformers
pip install -r requirements-models.txt

# Including SHAP, LIME & Matplotlib (recommended)
pip install -r requirements-explainability.txt
```

### Checking Artifacts & Running Tests

```bash
python -B scripts/check_project.py
python -B tests/run_all_tests.py
```

### Running Explainability Tools

```bash
# Run saved demonstration explanations
python -B scripts/explain_reviews.py

# Explain a custom aspect sentiment prediction (requires local model weights)
python -B scripts/explain_reviews.py --task absa --aspect charging --text "The charger does not work."
```

### Evaluating Human Aspect Labels

Open [outputs/extended-validation/Label-Amazon-aspects.html](outputs/extended-validation/Label-Amazon-aspects.html) in a browser, label the blinded sentence/aspect pairs, download the JSON file, and score it with:

```bash
python -B scripts/evaluate_human_aspects.py "path/to/ShopWiseAI-my-human-labels.json"
```

---

## 📊 Features

### Overall Sentiment Pipeline
- **Product-Disjoint Splits**: 600,000 English Amazon reviews across 2,000 products (`480k / 60k / 60k` reviews; `1,600 / 200 / 200` products).
- **Strict Checkpoint Auditing**: Verified restoration across all fine-tuned transformer checkpoints (DistilBERT 104 tensors, BERT 201, RoBERTa 201).
- **Error & Negation Analysis**: 10,000-review diagnostic slice comparing DistilBERT vs. Logistic Regression (77.26% vs. 69.93% on 3,193 negation reviews).

### Aspect-Based Sentiment Analysis (ABSA)
- **Leak-Free Sentence Grouping**: 2,313 SemEval laptop examples split with zero normalized-sentence overlap (`1,629 / 330 / 354`).
- **Estimated 1–5 Feature Ratings**: 1,958 product/aspect pairs derived from 78,968 sentence/aspect mentions across 200 test products.
- **Rule-Based Product Verdicts**: 52 `Recommended` (26%), 136 `Mixed` (68%), and 12 `Avoid` (6%).

### Explainability & Diagnostics
- **SHAP & LIME Explanations**: Interactive HTML report, JSON attributions, and side-by-side comparison graphs.
- **Mixed-Aspect Probes**: 14 authored multi-feature test sentences exposing cross-aspect feature confusion.
- **LIME Stability Study**: 40 LIME fits across 5 random seeds and 8 SHAP checks.

---

## 📈 Results

### Overall Sentiment (60,000-Review Held-Out Test Set)

| Model | Accuracy | Macro-F1 | Neutral F1 | Batched ms/review | Device |
|---|---:|---:|---:|---:|---|
| **RoBERTa-base** | **88.07%** | **0.7250** | **0.4393** | 5.7437 | cuda |
| BERT-base | 87.16% | 0.7112 | 0.4095 | 6.4016 | cuda |
| DistilBERT *(retained)* | 86.36% | 0.7029 | 0.3952 | 3.1886 | cuda |
| TF-IDF LogReg | 80.65% | 0.6296 | 0.3216 | 0.0289 | cpu |
| TF-IDF SVM | 84.49% | 0.6265 | 0.2774 | 0.0304 | cpu |
| RoBERTa Zero-Shot | 81.63% | 0.6003 | 0.1928 | 8.7493 | cuda |
| VADER | 76.86% | 0.4988 | 0.1197 | 0.3083 | cpu |

### Aspect-Based Sentiment Analysis (SemEval Laptop Test Split, 354 Examples)

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| **RoBERTa-base-ABSA** | **78.81%** | **0.7748** |
| BERT-base-ABSA | 73.45% | 0.7193 |
| DistilBERT-ABSA *(retained)* | 72.88% | 0.7160 |
| TF-IDF + SVM (aspect-aware) | 70.06% | 0.6586 |
| VADER (sentence-level) | 62.43% | 0.5918 |

### Product Verdicts (200 Held-Out Amazon Test Products)

| Verdict | Products | Share |
|---|---:|---:|
| Recommended | 52 | 26% |
| Mixed | 136 | 68% |
| Avoid | 12 | 6% |

### Graphs & Visualizations

| Sentiment Model Comparison | ABSA Model Comparison |
| :---: | :---: |
| ![Sentiment Comparison](outputs/visualizations/sentiment_comparison.png) | ![ABSA Comparison](outputs/visualizations/absa_comparison.png) |

| Dataset Summary | Aspect Rating Distribution |
| :---: | :---: |
| ![Dataset Summary](outputs/visualizations/dataset_summary.png) | ![Aspect Ratings](outputs/visualizations/aspect_ratings.png) |

| Product Verdicts | LIME Stability |
| :---: | :---: |
| ![Product Verdicts](outputs/visualizations/product_verdicts.png) | ![LIME Stability](outputs/visualizations/lime_stability.png) |

| Mixed-Aspect Diagnostic | SHAP vs. LIME Example |
| :---: | :---: |
| ![Mixed-Aspect Diagnostic](outputs/visualizations/mixed_aspect_diagnostic.png) | ![SHAP vs LIME](outputs/visualizations/shap_lime_example_2.png) |

Pre-computed results are available in `outputs/`:
- **outputs/notebooks/**: Four executed notebooks with full outputs and plots
- **outputs/results/**: JSON metrics, checkpoint audits, predictions, and [ShopWiseAI-results.html](outputs/results/ShopWiseAI-results.html)
- **outputs/tables/**: Comparison CSVs and [ShopWiseAI-results.xlsx](outputs/tables/ShopWiseAI-results.xlsx)
- **outputs/visualizations/**: Benchmark graphs, diagnostic plots, and XAI charts
- **outputs/paper/**: [ShopWiseAI-Final-Report.pdf](outputs/paper/ShopWiseAI-Final-Report.pdf) and Overleaf LaTeX source

---

## 📦 Dependencies

Core dependencies:
- Python 3.13
- PyTorch == 2.7.1
- Transformers == 5.15.0
- numpy == 2.2.3
- pandas == 2.3.1
- scikit-learn == 1.9.0
- shap == 0.52.0
- lime == 0.2.0.1
- matplotlib == 3.10.5
- joblib == 1.4.2

See `requirements.txt`, `requirements-models.txt`, and `requirements-explainability.txt` for exact specifications.

---

## 📝 Datasets

- **Amazon Reviews (English)**: 600,000 reviews across 2,000 products, partitioned into product-disjoint train (480k), validation (60k), and test (60k) sets. Labels are derived from star ratings (1–2 negative, 3 neutral, 4–5 positive).
- **SemEval Laptop ABSA**: 2,313 gold-labeled sentence/aspect examples (excluding conflicts), split by normalized sentence into train (1,629), validation (330), and test (354).

---

## ⚠️ Limitations

- The 1–5 aspect ratings convert predicted sentiment counts and are not customer-provided feature stars.
- Product verdicts (`Recommended` / `Mixed` / `Avoid`) are deterministic rules, not validated buying recommendations.
- Amazon-domain aspect sentiment accuracy remains unmeasured pending independent human labels; SemEval laptop ABSA scores do not establish Amazon accuracy.
- Classical and transformer sentiment models use different training budgets (full 480k vs. 100k sample).
- SHAP/LIME explain model outputs and do not prove correctness or causality.

---

## 🤝 Contributing

Contributions are welcome! Please feel free to open an issue or submit a Pull Request.

---

## 🙏 Acknowledgments

- SemEval ABSA benchmark organizers and dataset contributors
- Hugging Face Transformers (`distilbert-base-uncased`, `bert-base-uncased`, `roberta-base`)
- SHAP and LIME explainability library authors

---

<div align="center">
  <strong>Built with ❤️ for transparent, explainable review intelligence</strong><br/>
  <em>ShopWiseAI — because a star rating should tell you the whole story.</em>
</div>
