# ShopWiseAI

An explainable NLP framework for large-scale Amazon review sentiment classification, Aspect-Based Sentiment Analysis (ABSA), estimated feature-level ratings, and SHAP/LIME interpretability. **No app is planned or included.**

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-ee4c2c)
![Transformers](https://img.shields.io/badge/Transformers-5.15.0-ffd21e)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9.0-f7931e)
![Reviews](https://img.shields.io/badge/Amazon%20Reviews-600k-00b4d8)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-6c47ff)

**ShopWiseAI** processes **600,000 English Amazon reviews** across **2,000 products** using leak-free product-disjoint splits and **2,313 SemEval laptop gold ABSA pairs** using sentence-grouped splits. **RoBERTa-base** leads overall sentiment at **88.07% accuracy / 0.7250 macro-F1** and laptop ABSA at **78.81% / 0.7748 macro-F1**, while the retained **DistilBERT** pipeline runs faster (**3.19 vs. 5.74 ms/review** batched on GPU) to produce **1,958 estimated 1–5 product/aspect ratings** and rule-based verdicts across **200 held-out test products**.

---

## 🔭 Project Overview

A single average star rating hides what buyers actually love or hate about a product. A phone case can earn praise for fit while drawing sharp complaints about charging or battery life — yet naive summaries collapse both into one ambiguous number.

- **The Problem:** Most review sentiment pipelines leak products or sentences across train/test splits, rely on accuracy alone despite heavy class imbalance (`79.08%` positive reviews), ignore aspect-level polarity, and ship black-box predictions with no faithfulness or stability checks.
- **The ShopWiseAI Solution:** An end-to-end, strictly audited NLP research pipeline combining **product-disjoint sentiment classification**, **sentence-grouped ABSA**, **transparent rule-based feature ratings & verdicts**, and **SHAP/LIME attribution diagnostics** that openly expose cross-aspect confusion and surrogate limitations.

### **Key Innovations**
- **Product-Disjoint & Sentence-Grouped Evaluation:** Eliminates product memorization in Amazon splits (`1,600 / 200 / 200` products) and normalized-sentence overlap in SemEval ABSA splits (`1,629 / 330 / 354`).
- **Strict Checkpoint Restoration Audits:** Verifies exact tensor restoration and legacy LayerNorm renaming across all fine-tuned transformers (`DistilBERT`: `104`, `BERT`: `201`, `RoBERTa`: `201` tensors).
- **Speed–Accuracy Downstream Selection:** Benchmarks seven sentiment models and five ABSA models, retaining compact **DistilBERT** checkpoints for full 60,000-review product inference (`645.4 s`).
- **Transparent Rating & Verdict Rules:** Derives `1–5` estimated feature ratings across `1,958` product/aspect pairs (`78,968` mentions) and classifies products into `Recommended`, `Mixed`, or `Avoid` without hidden black-box scoring.
- **Diagnostic-First Explainability:** Pairs Partition SHAP (`128` evaluations) and LIME (`512` samples) with `14` authored mixed-aspect probes and a `40`-fit, `5`-seed LIME stability study to measure *where* explanations succeed and *where* they fail.

---

## 🏗️ The Architecture

ShopWiseAI follows a **6-Phase End-to-End Research Pipeline**:

| Phase | Module | Technology / Method | Function |
| :--- | :--- | :--- | :--- |
| **1** | **Data Engineering** | Product-Disjoint & Sentence-Grouped Splits | Leak-free partitioning of `600,000` Amazon reviews and `2,313` SemEval laptop ABSA pairs |
| **2** | **Sentiment Benchmarking** | VADER, TF-IDF, DistilBERT, BERT, RoBERTa | Compares classical and transformer classifiers on the same `60,000`-review test set |
| **3** | **ABSA Benchmarking** | VADER, Aspect SVM, DistilBERT, BERT, RoBERTa | Evaluates aspect-conditioned polarity on `354` unseen laptop test examples |
| **4** | **Checkpoint Auditing** | Strict State-Dict Verification (`src/checkpoints.py`) | Confirms exact tensor restoration and hash provenance before downstream inference |
| **5** | **Product Aggregation** | Deterministic Rules (`src/aspects.py`, `src/verdict.py`) | Converts `78,968` mentions into `1,958` estimated `1–5` ratings and `200` product verdicts |
| **6** | **XAI & Diagnostics** | Partition SHAP, LIME & Mixed-Aspect Probes | Measures token attribution, seed stability (`5` seeds), and cross-aspect confusion |

```mermaid
flowchart LR
    subgraph D["Data & Validation"]
        A(["Amazon Reviews<br/>600k Reviews"]) --> V["Split & Schema Checks"]
        S(["SemEval Laptop<br/>2,313 ABSA Pairs"]) --> V
    end

    subgraph M["Modeling & Audit"]
        V --> SM["Sentiment Models<br/>VADER · TF-IDF<br/>DistilBERT · BERT · RoBERTa"]
        V --> AM["ABSA Models<br/>VADER · SVM<br/>DistilBERT · BERT · RoBERTa"]
        SM --> AU["Checkpoint Audits"]
        AM --> AU
    end

    subgraph P["Product Pipeline"]
        AU --> RS["DistilBERT Sentiment<br/>86.36% Acc · 0.7029 F1"]
        AU --> RA["DistilBERT ABSA<br/>72.88% Acc · 0.7160 F1"]
        RS --> AG["78,968 Mentions<br/>1–5 Feature Ratings"]
        RA --> AG
        AG --> VD["Product Verdicts<br/>52 Rec · 136 Mixed · 12 Avoid"]
    end

    subgraph X["Explainability"]
        RS --> XAI["SHAP & LIME"]
        RA --> XAI
        XAI --> DG["14 Probes &<br/>5-Seed Stability"]
    end

    VD --> O[("outputs/<br/>Notebooks · Tables<br/>Graphs · Reports")]
    DG --> O
```

### How a Review Is Analyzed

```text
Input Review: "The case fits perfectly, but the charger does not work."
        │
        ├─▶ Overall Sentiment Model (DistilBERT)
        │         └─▶ Class probabilities (Negative / Neutral / Positive)
        │
        ├─▶ Aspect Matcher + ABSA Model (DistilBERT-ABSA)
        │         ├─▶ Fixed aspect: "case"     → tested for cross-aspect leakage
        │         └─▶ Fixed aspect: "charging" → polarity probability
        │
        ├─▶ Product Aggregation & Verdict Rules
        │         └─▶ 1–5 estimated aspect ratings + Recommended / Mixed / Avoid
        │
        └─▶ Explainability Engine (SHAP & LIME)
                  └─▶ Token-level attribution graph + stability & fidelity checks
```

---

## 🧠 Deep Dive: Why Each Component Is Used

### **1. Leak-Free Splits (`src/data_validation.py`)**
- **Input:** `600,000` English Amazon reviews (`2,000` products) and `2,313` non-conflict SemEval laptop sentence/aspect examples.
- **Why Disjoint & Grouped?** Random review splits leak product-specific vocabulary across train and test, while random ABSA splits leak duplicate sentences across partitions. Grouping by `parent_asin` and normalized sentence text prevents inflated scores.
- **Purpose:** Ensures reported metrics reflect generalization to unseen products and unseen sentences rather than memorization.

### **2. Fine-Tuned Transformers & Checkpoint Audits (`src/checkpoints.py`)**
- **Input:** Star-derived overall sentiment labels (`1–2` negative, `3` neutral, `4–5` positive) and gold SemEval aspect polarity labels.
- **Why Retain DistilBERT Over RoBERTa?** Although **RoBERTa-base** achieves the highest scores on both benchmarks, **DistilBERT** runs nearly **1.8× faster** in batched GPU sentiment inference (`3.1886` vs. `5.7437 ms/review`) while staying within `1.71 pp` accuracy (`86.36%` vs. `88.07%`). Strict restoration auditing (`104` tensors, legacy LayerNorm normalization) guarantees downstream inference matches the exact validated checkpoint.
- **Purpose:** Balances throughput and accuracy for processing all `60,000` held-out test reviews cleanly and reproducibly.

### **3. Estimated Feature Ratings & Verdict Rules (`src/aspects.py`, `src/verdict.py`)**
- **Input:** `78,968` aspect mentions predicted across `200` test products (`300` reviews per product).
- **Design:** Aggregates predicted positive, neutral, and negative counts per product/aspect pair into a `1–5` estimated score and maps product-level evidence to `Recommended`, `Mixed`, or `Avoid` bands.
- **Purpose:** Makes every verdict auditable back to review counts and evidence volume instead of relying on an opaque learned ranker.

### **4. Explainability & Diagnostic Engine (`src/explainability.py`)**
- **Input:** Recovered CPU weights of the retained DistilBERT sentiment and ABSA models.
- **Design:** Runs **Partition SHAP** (hierarchical Owen values, `[MASK]`, `128` evals, exact probability reconstruction) alongside **LIME** (`512` masked samples, position-specific words, `12` features) across fixed-aspect ABSA inputs, `14` authored mixed-aspect probes, and `5` random seeds (`40` fits).
- **Purpose:** Tests *why* predictions happen and exposes failure modes — such as charger complaints flipping the sentiment of a praised case — rather than treating explanations as proof of correctness.

---

## 📊 Performance Results & Visualizations

### **Overall Sentiment (60,000-Review Held-Out Test Set)**

| Model | Accuracy | Macro-F1 | Neutral F1 | Batched ms/review | Device |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RoBERTa-base** | **88.07%** | **0.7250** | **0.4393** | 5.7437 | cuda |
| BERT-base | 87.16% | 0.7112 | 0.4095 | 6.4016 | cuda |
| DistilBERT *(retained)* | 86.36% | 0.7029 | 0.3952 | 3.1886 | cuda |
| TF-IDF LogReg | 80.65% | 0.6296 | 0.3216 | 0.0289 | cpu |
| TF-IDF SVM | 84.49% | 0.6265 | 0.2774 | 0.0304 | cpu |
| RoBERTa Zero-Shot | 81.63% | 0.6003 | 0.1928 | 8.7493 | cuda |
| VADER | 76.86% | 0.4988 | 0.1197 | 0.3083 | cpu |

> *Why Macro-F1 matters here:* Always predicting positive yields **79.08% accuracy** due to class imbalance. Notice that **TF-IDF SVM** (`84.49%` accuracy) scores **lower** on Macro-F1 (`0.6265`) than **TF-IDF LogReg** (`80.65%` accuracy, `0.6296` Macro-F1) because SVM sacrifices **Neutral** recall (`0.2774` vs. `0.3216`). Neutral remains the hardest class for every model (`0.1197` VADER → `0.4393` RoBERTa) because 3-star reviews often mix praise and criticism. Note that classical models train on the full `480k` split while transformers use a `100k` sample; throughput figures mix CPU and GPU runs and are not controlled single-review latency benchmarks.

### **Aspect-Based Sentiment Analysis (SemEval Laptop Test Split, 354 Examples)**

| Model | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| **RoBERTa-base-ABSA** | **78.81%** | **0.7748** |
| BERT-base-ABSA | 73.45% | 0.7193 |
| DistilBERT-ABSA *(retained)* | 72.88% | 0.7160 |
| TF-IDF + SVM (aspect-aware) | 70.06% | 0.6586 |
| VADER (sentence-level) | 62.43% | 0.5918 |

> *Why transformers outperform baselines:* **VADER** (`62.43%`) has no aspect-specific input and scores the whole sentence identically for every feature. **RoBERTa-base-ABSA** leads strongly on the sentence-grouped split, while **BERT** and **DistilBERT** sit within `0.57 pp` accuracy (`73.45%` vs. `72.88%`). All three checkpoints passed strict restoration audits. These scores measure **laptop-domain** ABSA — not Amazon aspect accuracy.

### **Error & Negation Analysis (10,000-Review Amazon Test Sample)**

| Comparison Outcome | Reviews | Why It Matters |
| :--- | :---: | :--- |
| Both correct (DistilBERT & LogReg) | `7,628` | Unambiguous lexical sentiment is easy for both linear and contextual models |
| **Only DistilBERT correct** | **`1,006`** | Contextual attention resolves phrasing, sarcasm, and negation cues |
| Only TF-IDF LogReg correct | `441` | Linear n-grams still catch a subset of direct keyword reviews |
| Both wrong | `925` | Ambiguous or noisy star-derived labels limit both model families |

> *Negation slice (`3,193` reviews):* **DistilBERT** reaches **77.26% accuracy** vs. **69.93%** for **TF-IDF LogReg** (`+7.33 pp`), showing why bidirectional attention handles phrases like *"does not work"* much better than bag-of-words weighting.

### **Product Verdicts (200 Held-Out Amazon Test Products)**

| Verdict | Products | Share | Interpretation |
| :--- | :---: | :---: | :--- |
| **Recommended** | 52 | 26% | Consistently positive review evidence under deterministic thresholds |
| **Mixed** | 136 | 68% | Majority of real products receive conflicting feedback across features |
| **Avoid** | 12 | 6% | Predominantly negative evidence across reviews and aspects |

> *Why most products are Mixed (`68%`):* Real-world consumer electronics rarely excel on every dimension simultaneously; separating `78,968` mentions into `1,958` product/aspect pairs surfaces trade-offs that average star ratings conceal.

---

### **1. LIME Seed Stability & Surrogate Fidelity**
Running **40 LIME fits** across **8 ABSA examples** and **5 random seeds** checks whether local explanations are consistent and faithful to the underlying model.
- *Left panel:* Measures top-5 word **Jaccard overlap** across seeds — showing where LIME consistently highlights the same tokens vs. where sampling variance shifts rankings.
- *Right panel:* Shows local surrogate **R²** — revealing that some examples achieve tight approximation while others leave substantial residuals. `R²` measures surrogate fidelity, *not* classifier accuracy.

![LIME Stability](outputs/visualizations/lime_stability.png)

### **2. Mixed-Aspect Diagnostic (Exposing Feature Confusion)**
Authored multi-feature probes (`14` test sentences) test whether the laptop-trained ABSA model separates competing clauses correctly.
- *Finding:* A sentence praising the case (`"fits perfectly"`) alongside a negative charger clause causes negative sentiment from the **charger** clause to spill over and flip the predicted polarity for **case**.
- *Why this is included:* Disclosing cross-aspect confusion proves why explainability diagnostics are essential before trusting automated aspect ratings on Amazon reviews.

![Mixed-Aspect Diagnostic](outputs/visualizations/mixed_aspect_diagnostic.png)

### **3. Explainable AI: Root-Cause Token Attribution (SHAP vs. LIME)**
Both methods explain the original predicted class using the verified CPU DistilBERT weights (`104` strictly restored tensors). Partition SHAP achieves near-zero probability reconstruction error (exact additivity), while LIME fits a local linear surrogate over `512` perturbations.

| Example 1: Positive Overall Sentiment | Example 2: Negative Overall Sentiment |
| :---: | :---: |
| ![SHAP vs LIME Example 1](outputs/visualizations/shap_lime_example_1.png) | ![SHAP vs LIME Example 2](outputs/visualizations/shap_lime_example_2.png) |

- **Example 1** (*"The case fits perfectly and feels sturdy."*): Predicted **positive** (`p = 0.9845`). Both SHAP (`max error = 0`) and LIME (`R² = 0.859`) concentrate weight on positive cues (`"sturdy"`, `"perfectly"`, `"fits"`).
- **Example 2** (*"The charger does not work and gets very hot."*): Predicted **negative** (`p = 0.8688`). Both SHAP (`max error = 5.55e-17`) and LIME (`R² = 0.844`) isolate the negation pair (`"not"`, `"work"`) and the `"charger"` tokens driving the negative decision.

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
