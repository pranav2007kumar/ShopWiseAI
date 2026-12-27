# ShopWiseAI

An explainable, aspect-level NLP framework for analyzing large-scale Amazon product reviews (**Overall Sentiment**, **Aspect Sentiment**, **Estimated Feature Ratings**, and **SHAP/LIME Explanations**).

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-5.15.0-FFD21E?logo=huggingface&logoColor=black)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.9.0-F7931E?logo=scikitlearn&logoColor=white)
![XAI](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-6C47FF)
![Reviews](https://img.shields.io/badge/Amazon%20Reviews-600%2C000-00b4d8)

**ShopWiseAI** evaluates classical and transformer models across **600,000 English Amazon reviews** (product-disjoint splits) and **2,313 SemEval laptop ABSA pairs** (sentence-grouped splits). On the held-out test sets, **RoBERTa-base** leads overall sentiment (**88.07% accuracy / 0.7250 macro-F1**) and ABSA (**78.81% / 0.7748**), while the faster retained **DistilBERT** models (**86.36% / 0.7029** and **72.88% / 0.7160**) process **60,000 test reviews** across **200 products** into **78,968 aspect mentions**, **1,958 estimated 1–5 feature ratings**, and rule-based product verdicts (**52 Recommended, 136 Mixed, 12 Avoid**) paired with audited SHAP and LIME explanations.

> **No app is planned or included.** This repository contains the research codebase, executed notebooks, benchmark tables, graphs, and validation reports.

---

## 🔭 Project Overview

A single average star rating hides what customers actually like or dislike about a product. A review such as *"The case looks nice, but the battery is terrible"* mixes praise and criticism that a coarse rating or document-level sentiment score collapses into one label.

- **The Problem:** Overall star averages conceal feature-level defects, class-imbalanced accuracy hides weak neutral predictions (always predicting positive achieves **79.08% accuracy**), random splits leak product or sentence patterns across partitions, and black-box transformer predictions rarely show *which words* drove a verdict—or whether those explanations are stable and faithful.
- **The ShopWiseAI Solution:** A leak-free, end-to-end research pipeline that pairs **product-disjoint** and **sentence-grouped** evaluation with **strict checkpoint restoration audits**, **aspect-level aggregation and deterministic verdict rules**, and **multi-seed SHAP/LIME diagnostic validation** that exposes model failures instead of hiding them.

### **Key Innovations**
- **Leak-Free Partitioning:** Enforces zero product overlap across Amazon partitions (`480k / 60k / 60k` reviews; `1,600 / 200 / 200` products) and zero normalized-sentence overlap across SemEval laptop splits (`1,629 / 330 / 354` examples).
- **Strict Checkpoint Restoration Audits:** Normalizes legacy `LayerNorm` parameter names and verifies every tensor on reload (**DistilBERT: 104**, **BERT: 201**, **RoBERTa: 201**) with pinned SHA-256 hashes.
- **Balanced Sentiment & ABSA Benchmarking:** Evaluates **7 overall sentiment models** and **5 ABSA models** using **macro-F1** and **neutral-class F1** alongside accuracy to defeat majority-class bias.
- **Deterministic Product Summaries:** Aggregates **78,968 predicted aspect mentions** into **1,958 estimated 1–5 feature ratings** and transparent `Recommended` / `Mixed` / `Avoid` rules across **200 held-out products**.
- **Audited Explainability (SHAP + LIME):** Combines **Partition SHAP** (verified numerical additivity down to `0.00e+00` error) with **5-seed LIME stability tests** (**40 fits**) and **14 authored mixed-aspect probes** to quantify both fidelity and cross-aspect confusion.

---

## 🏛️ System Architecture

| Phase | Module | Technology / Method | Function |
| :--- | :--- | :--- | :--- |
| **1** | **Data Engineering** | Product-Disjoint & Sentence-Grouped Splits | Eliminates product and duplicate-sentence leakage (`600k` Amazon + `2,313` SemEval) |
| **2** | **Sentiment Modeling** | VADER, TF-IDF (LogReg/SVM), DistilBERT, BERT, RoBERTa | Benchmarks 7 overall sentiment models on star-derived 3-class labels |
| **3** | **Aspect Modeling** | VADER, Aspect SVM, DistilBERT, BERT, RoBERTa | Benchmarks 5 ABSA models on gold SemEval laptop aspect sentiment |
| **4** | **Checkpoint Audits** | `src/checkpoints.py` | Enforces strict tensor restoration and SHA-256 hash verification |
| **5** | **Aggregation & Verdicts** | `src/aspects.py`, `src/verdict.py` | Converts `78,968` mentions into `1–5` feature ratings and rule-based verdicts |
| **6** | **XAI & Diagnostics** | Partition SHAP, LIME, Probes (`src/explainability.py`) | Explains token attributions, tests 5-seed stability, and exposes feature confusion |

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
Input Review: "The case looks nice, but the battery is terrible."
        │
        ├─▶ Overall Sentiment (DistilBERT)
        │         └─▶ Negative / Neutral / Positive probabilities
        │
        ├─▶ Aspect Matcher + ABSA (DistilBERT-ABSA)
        │         ├─▶ Aspect: "case"    → Positive
        │         └─▶ Aspect: "battery" → Negative
        │
        ├─▶ Aggregation & Verdict Rules
        │         └─▶ Estimated 1–5 feature ratings + Recommended / Mixed / Avoid
        │
        └─▶ Explainability Engine (Partition SHAP & LIME)
                  └─▶ Token attributions + reconstruction & surrogate R² checks
```

---

## 🧠 Deep Dive: Why Each Component Is Used

### **1. Leak-Free Data Partitioning (`src/data_validation.py`)**
- **Input:** `600,000` English Amazon reviews (`2,000` products, `300` reviews each) and `2,313` SemEval laptop aspect examples (conflict labels excluded).
- **Design:** Amazon is split by **product ID** (`1,600 / 200 / 200` products); SemEval is split by **normalized sentence** (`1,629 / 330 / 354` rows).
- **Why It Matters:** Naive random splits allow reviews of the same product or near-identical sentences to appear in both training and test sets, artificially inflating scores. Grouping guarantees every reported test metric reflects unseen products and unseen sentences.

### **2. Checkpoint Auditing & Model Retention (`src/checkpoints.py`)**
- **Input:** Fine-tuned checkpoints for DistilBERT, BERT, and RoBERTa across both sentiment and ABSA tasks.
- **Design:** Normalizes legacy `LayerNorm` tensor names prior to loading and verifies strict full-model restoration (**104 / 201 / 201** tensors) alongside SHA-256 weight verification.
- **Why DistilBERT Was Retained Over RoBERTa:** Although RoBERTa achieves the highest accuracy and macro-F1 on both tasks, DistilBERT offers nearly **2× faster batched GPU inference** (`3.19 ms/review` vs. `5.74 ms/review`) with a compact checkpoint, making downstream processing of all `60,000` test reviews practical (**645.4 s** total run). All benchmark comparison weights for BERT and RoBERTa remain documented in the notebooks and tables.

### **3. Aspect-Based Ratings & Rule-Based Verdicts (`src/aspects.py`, `src/verdict.py`)**
- **Input:** Sentence/aspect pairs matched from Amazon test reviews and classified by DistilBERT-ABSA.
- **Design:** Aggregates predicted positive/neutral/negative counts per product and aspect into estimated **1–5 feature ratings** and deterministic verdict bands (`Recommended`, `Mixed`, `Avoid`).
- **Why Deterministic Rules?** Unlike opaque neural recommenders, explicit count-based rules make every verdict directly auditable back to the underlying review evidence and let readers inspect mention volume before trusting a label.

### **4. Explainability & Failure Diagnostics (`src/explainability.py`)**
- **Input:** Saved DistilBERT sentiment and ABSA models (`[MASK]` token perturbation; `128` evaluations for Partition SHAP; `512` samples, `12` features for LIME).
- **Design:** Computes hierarchical Owen values (Partition SHAP) and local linear surrogates (LIME), then stress-tests them with **5 random seeds** (`7, 21, 42, 84, 123`) and **14 authored mixed-aspect probes**.
- **Why Audit the Explanations Too?** A single pretty bar chart can mislead. Testing multiple seeds reveals ranking instability and original-input surrogate error (up to **31.9 percentage points** for aspect `case`), while mixed-aspect probes catch cross-aspect sentiment leakage directly.

---

## 📊 Performance Results & Visualizations

### Overall Sentiment Comparison (60,000 Held-Out Reviews)

| Model | Accuracy | Macro-F1 | Neutral F1 | Batched ms/review | Device |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RoBERTa-base** | **88.07%** | **0.7250** | **0.4393** | 5.7437 | cuda |
| BERT-base | 87.16% | 0.7112 | 0.4095 | 6.4016 | cuda |
| DistilBERT *(retained)* | 86.36% | 0.7029 | 0.3952 | 3.1886 | cuda |
| TF-IDF LogReg | 80.65% | 0.6296 | 0.3216 | 0.0289 | cpu |
| TF-IDF SVM | 84.49% | 0.6265 | 0.2774 | 0.0304 | cpu |
| RoBERTa Zero-Shot | 81.63% | 0.6003 | 0.1928 | 8.7493 | cuda |
| VADER | 76.86% | 0.4988 | 0.1197 | 0.3083 | cpu |

> **Why every metric tells a different story:**
> - **Why Accuracy Alone Misleads:** Always predicting `positive` yields **79.08% accuracy** due to class skew. `VADER` (`76.86%`) actually trails that trivial baseline, which is why **macro-F1** is tracked alongside accuracy.
> - **Why `TF-IDF LogReg` Beats `SVM` on Macro-F1:** `SVM` scores **+3.84 pp higher accuracy** (`84.49%` vs. `80.65%`) by favoring majority classes, while `LogReg` handles the minority `neutral` class better (**0.3216** vs. **0.2774** neutral F1), lifting macro-F1.
> - **Why Neutral Remains Hardest:** Even the best fine-tuned model (`RoBERTa-base`) reaches only **0.4393 neutral F1** because 3-star reviews often combine praise and complaints in one text.
> - **Why Throughput Is Not a Controlled Speedup:** Classical models ran on CPU and transformers on GPU with different training budgets (`480k` full train vs. `100k` sample). Numbers reflect recorded runs, not controlled single-review latency benchmarks.

### Aspect-Based Sentiment Comparison (SemEval Laptop Test Split, 354 Examples)

| Model | Accuracy | Macro-F1 |
| :--- | :---: | :---: |
| **RoBERTa-base-ABSA** | **78.81%** | **0.7748** |
| BERT-base-ABSA | 73.45% | 0.7193 |
| DistilBERT-ABSA *(retained)* | 72.88% | 0.7160 |
| TF-IDF + SVM (aspect-aware) | 70.06% | 0.6586 |
| VADER (sentence-level) | 62.43% | 0.5918 |

> **Why transformer ABSA beats lexicon and SVM baselines:**
> - `VADER` scores lowest (**62.43% / 0.5918**) because it is **aspect-agnostic**—it outputs one polarity for the whole sentence regardless of which feature is queried.
> - `DistilBERT-ABSA` outperforms the aspect-aware SVM (**+5.74 pp macro-F1**) by modeling contextual links between opinion words and the target aspect, and lands close to `BERT-base-ABSA` (**0.7160** vs. **0.7193**) at lower inference cost.
> - **Domain caveat:** These scores measure **laptop-domain** gold labels (`354` test rows), not Amazon-domain aspect accuracy.

---

### **1. Error & Negation Analysis (Why Context Matters)**
On a seed-42 diagnostic slice of **10,000 Amazon test reviews**, **DistilBERT** and **TF-IDF Logistic Regression** behave very differently on negated phrasing:
- **Both correct:** `7,628` reviews | **Both wrong:** `925` reviews
- **Only DistilBERT correct:** `1,006` reviews vs. **Only LogReg correct:** `441` reviews
- **Negation Slice (`3,193` reviews):** DistilBERT reaches **77.26% accuracy** vs. **69.93%** for Logistic Regression (**+7.33 pp**).
- **Why?** Bag-of-words n-grams treat negation words loosely when separated from sentiment adjectives (e.g., *"does not hold a charge well at all"*), whereas self-attention links negation scope directly to the affected predicate. This is an observational slice on star-derived labels, not a causal proof.

### **2. Mixed-Aspect Diagnostic (Why Feature Confusion Happens)**
To test whether a laptop-trained ABSA model separates conflicting opinions in a single Amazon-style sentence, we ran **14 authored mixed-feature probes** (**4 of 14** disagreed with expected labels):
- **Isolated clause:** *"The case fits perfectly."* → `case`: **positive** (negative probability **6.3%**)
- **Mixed sentence:** *"The case fits perfectly, but the charger does not work."* → `case`: **negative** (negative probability jumps to **85.6%**)
- **Reversed order:** *"The charger does not work, but the case fits perfectly."* → `case`: **negative** (**86.6%**)
- **Why it happens:** Even though the aspect term `case` is explicitly fixed, strong negative cues from the unrelated `charger` clause bleed into the representation. The battery/screen probe showed a similar issue, and *"The battery lasts all day."* alone was predicted `neutral`—highlighting both cross-aspect interference and domain-shift sensitivity from laptop training data.

![Mixed-Aspect Diagnostic](outputs/visualizations/mixed_aspect_diagnostic.png)

### **3. LIME Seed Stability & Fidelity (Why One Explanation Isn't Enough)**
We ran **40 LIME fits** across **8 ABSA examples** (2 authored probes + 6 real unlabeled Amazon sentences) using **5 random seeds** (`7, 21, 42, 84, 123`), alongside **8 Partition SHAP** checks:
- **Top-five Jaccard overlap** ranges from **0.652** (`screen`) to **1.000** (`battery`, `price`, `quality`), with high signed weight cosine similarity (**0.906–0.999**).
- **Why high `R²` can still mislead:** Local surrogate `R²` sits between **0.642** (`battery`) and **0.928** (`quality`), yet the **maximum probability discrepancy at the original input** reaches **31.9 percentage points** for aspect `case` (and **31.0 pp** for `charging`)—versus just **0.4 pp** for `quality`.
- **Takeaway:** Reasonable local `R²` and stable word rankings do **not** guarantee a faithful probability approximation at the unperturbed sentence. By contrast, Partition SHAP achieved **0.00e+00** maximum numerical reconstruction error (additivity check only—not a proof of semantic correctness).

![LIME Seed Stability](outputs/visualizations/lime_stability.png)

### **4. Explainable AI Attributions (SHAP vs. LIME)**
Both plots below compare **Partition SHAP** (left, probability contribution via hierarchical Owen values) against **LIME** (right, local linear surrogate coefficients). Green bars push toward the displayed predicted class; red bars push away.

- **Example 1 — Overall Sentiment (`Positive`):** *"The case fits perfectly and feels sturdy."*
  - **Result:** SHAP reconstruction error = **`0`**, LIME local **`R² = 0.859`**.
  - **Why:** Both methods surface clean praise tokens (`perfectly`, `sturdy`, `fits`) as the dominant positive drivers, showing agreement on straightforward single-polarity reviews.
- **Example 2 — Overall Sentiment (`Negative`):** *"The charger does not work and gets very hot."*
  - **Result:** SHAP reconstruction error = **`5.55e-17`**, LIME local **`R² = 0.844`**.
  - **Why:** Both methods concentrate weight on `not` and `work`, confirming the model responds directly to the negated defect phrase rather than surface punctuation or stop words.

| Example 1 — Positive Review | Example 2 — Negative Review |
| :---: | :---: |
| ![SHAP vs LIME Example 1](outputs/visualizations/shap_lime_example_1.png) | ![SHAP vs LIME Example 2](outputs/visualizations/shap_lime_example_2.png) |

*(Additional mixed-aspect attribution plots—Examples 3 & 4—are preserved in `outputs/visualizations/` and `outputs/explainability/ShopWiseAI-SHAP-LIME.html`.)*

### **5. Product-Level Outcomes (200 Held-Out Amazon Products)**
Processing all **60,000 test reviews** (**300 reviews per product**, **645.4 s** runtime) extracted **78,968 sentence/aspect mentions** across **1,958 product/aspect rows**:

| Verdict | Products | Share | Why Products Land Here |
| :--- | :---: | :---: | :--- |
| **Recommended** | 52 | 26% | Consistently strong predicted sentiment across sufficient review evidence |
| **Mixed** | 136 | 68% | Most common—real products attract praise on some features (e.g., fit) and complaints on others (e.g., battery/charging) |
| **Avoid** | 12 | 6% | Concentrated negative predicted sentiment meeting the rule threshold |

> *These labels summarize predicted review evidence via transparent rules—they are not independently verified buying advice.*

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
│   ├── visualizations/                     # Graphs and SHAP/LIME diagnostic plots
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

---

## 🚀 Getting Started

### Prerequisites
- Python 3.13 (or 3.10+ compatible environment)
- GPU recommended only if re-running transformer training or inference locally
- Saved notebooks, tables, graphs, and reports can be inspected without training or a GPU

### Installation
```bash
git clone https://github.com/pranav2007kumar/ShopWiseAI.git
cd ShopWiseAI

# Core analysis only
pip install -r requirements.txt

# Including PyTorch & Transformers
pip install -r requirements-models.txt

# Including SHAP, LIME & Matplotlib (recommended)
pip install -r requirements-explainability.txt
```

### Verify Artifacts & Run Tests
```bash
python -B scripts/check_project.py
python -B tests/run_all_tests.py
```

### Generate Explanations
```bash
# Run saved demonstration explanations
python -B scripts/explain_reviews.py

# Explain a custom aspect prediction (requires local model weights)
python -B scripts/explain_reviews.py --task absa --aspect charging --text "The charger does not work."
```

### Score Independent Human Aspect Labels
Open [outputs/extended-validation/Label-Amazon-aspects.html](outputs/extended-validation/Label-Amazon-aspects.html), label the 200 blinded sentence/aspect pairs, download the JSON file, and run:

```bash
python -B scripts/evaluate_human_aspects.py "path/to/ShopWiseAI-my-human-labels.json"
```

---

## 📝 Datasets & Dependencies

Three files exceeding GitHub's 100 MB limit are excluded via `.gitignore`:
- `data/processed/reviews_train.csv` (382 MB)
- `models/notebook-2-v3/distilbert-sentiment/model.safetensors` (255 MB)
- `models/notebook-3-v3/distilbert-absa/model.safetensors` (255 MB)

Included datasets:
- **Amazon Reviews (English):** `600,000` reviews across `2,000` products (`480k / 60k / 60k` product-disjoint splits). Overall labels derive from star ratings (`1–2` negative, `3` neutral, `4–5` positive).
- **SemEval Laptop ABSA:** `2,313` gold-labeled sentence/aspect pairs (`1,629 / 330 / 354` sentence-grouped splits, conflict labels removed).

Core dependencies are listed in `requirements.txt`, `requirements-models.txt`, and `requirements-explainability.txt` (`PyTorch 2.7.1`, `Transformers 5.15.0`, `numpy 2.2.3`, `pandas 2.3.1`, `scikit-learn 1.9.0`, `shap 0.52.0`, `lime 0.2.0.1`, `matplotlib 3.10.5`, `joblib 1.4.2`).

---

## ⚠️ Limitations

- The **1–5 aspect ratings** convert predicted sentiment counts; they are not customer-provided feature stars.
- **Product verdicts** (`Recommended` / `Mixed` / `Avoid`) are deterministic rules, not validated buying recommendations.
- **Amazon-domain aspect accuracy** remains unmeasured pending independent human labels; SemEval laptop scores do not establish Amazon accuracy.
- Classical and transformer sentiment models use **different training budgets** (`480k` full train vs. `100k` sample), and single-split comparisons do not establish statistical significance.
- **SHAP/LIME** explain local model outputs under `[MASK]` perturbations and do not prove correctness, causality, or model-wide faithfulness.

---

## 🙏 Acknowledgments

- SemEval ABSA benchmark organizers and dataset contributors
- Hugging Face Transformers (`distilbert-base-uncased`, `bert-base-uncased`, `roberta-base`)
- SHAP and LIME explainability library authors

Contributions and issues are welcome via Pull Request.

---

<div align="center">
  <strong>Built with ❤️ for transparent, explainable review intelligence</strong><br/>
  <em>ShopWiseAI — because a star rating should tell you the whole story.</em>
</div>
