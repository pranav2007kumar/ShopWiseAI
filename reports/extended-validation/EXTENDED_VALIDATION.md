# ShopWiseAI: Amazon validation and explanation stability

## 1. Human evaluation — ready for labelling

Prepared 200 real Amazon sentence/aspect pairs: 17 each for the first eight aspects and 16 each for the other four. Sampling uses seed 42, deduplicates sentence/aspect pairs, and restricts sentences to 5–55 words. All inputs fit the model's 128-token budget (maximum 93), including the paired aspect. This is a feature-balanced pilot, not an estimate of whole-dataset accuracy.

Open **Label-Amazon-aspects.html**, read the named feature, choose a label and click Next. Your progress stays in this browser. Click **Download my labels** when done, and provide that JSON file for scoring. Model answers are deliberately hidden. The source item list records review row and product ID, without customer IDs.

Use positive, negative or neutral for three-class scoring. Use mixed for both praise and complaint about the same feature; not_applicable for lexicon false matches; unclear for insufficient context. These last categories are reported separately, not forced into a sentiment class. Overall stars are not feature gold labels.

Amazon feature accuracy is **pending human labels**. To score: `python scripts/evaluate_human_aspects.py <downloaded-labels.json>`. Ideally ask a second person to independently label a subset and resolve disagreements before reporting gold accuracy.

## 2. Mixed-feature diagnostic probes

These are authored tests with explicit expected interpretations. They measure these sentences only; they do not replace independent Amazon labels. Models, verdict rules and original benchmark scores remain unchanged.

| Sentence | Aspect | Authored expectation | Model prediction | Matches expectation? |
|---|---|---|---|---|
| The case fits perfectly. | case | positive | positive | Yes |
| The charger does not work. | charging | negative | negative | Yes |
| The case fits perfectly, but the charger does not work. | case | positive | negative | No |
| The case fits perfectly, but the charger does not work. | charging | negative | negative | Yes |
| The charger does not work, but the case fits perfectly. | case | positive | negative | No |
| The charger does not work, but the case fits perfectly. | charging | negative | negative | Yes |
| The case fits perfectly and the charger works well. | case | positive | positive | Yes |
| The case fits perfectly and the charger works well. | charging | positive | positive | Yes |
| The case fits badly and the charger does not work. | case | negative | negative | Yes |
| The case fits badly and the charger does not work. | charging | negative | negative | Yes |
| The battery lasts all day, but the screen is cracked. | battery | positive | negative | No |
| The battery lasts all day, but the screen is cracked. | screen | negative | negative | Yes |
| The battery lasts all day. | battery | positive | neutral | No |
| The screen is cracked. | screen | negative | negative | Yes |

4 of the 14 authored probes disagree with the expected interpretation. This small designed test is not Amazon accuracy.

For the praised case, negative probability is 6.3% in the isolated clause, 85.6% with the charger complaint, and 86.6% with reversed clause order.

The battery/screen pair also produces a negative battery prediction despite praise for battery life. Even the isolated battery praise is labelled neutral. This suggests both mixed-feature interference and difficulty interpreting some transferred feature opinions in these probes; attribution alone cannot identify the training cause.

Comparing the isolated sentence, mixed sentence and reversed clause order tests sensitivity to other feature opinions. A changed prediction is observational evidence under these edits; it does not establish a general causal mechanism. Clause splitting could lose negation or context and is not deployed as a fix without a human-labelled evaluation.

## 3. LIME stability and broader SHAP evidence

Eight ABSA examples: two authored mixed-aspect probes and six real unlabelled Amazon sentences. LIME uses five seeds (7, 21, 42, 84, 123), 512 masked samples per seed, and up to 12 features. SHAP uses 128 evaluations per example with the same fixed aspect. All 40 LIME fits and eight SHAP reconstructions are checked.

Top-five Jaccard compares the positions of the five largest absolute word weights between every seed pair (1 = identical sets; 0 = no overlap). It does not compare weight magnitude or token order. Coefficient cosine compares signed weight vectors aligned by word position, with unselected features represented by zero (1 = same normalized vector). Per-word means, standard deviations and selection counts are saved separately. Local R² measures surrogate fit, not accuracy. These small local experiments cannot establish model-wide stability.

| Example | Aspect | Source | Prediction | Mean top-five Jaccard | Mean coefficient cosine | Local R² range | Max surrogate probability error |
|---|---|---|---|---:|---:|---:|---:|
| 1 | case | authored probe | negative | 0.800 | 0.991 | 0.775–0.800 | 0.319 |
| 2 | charging | authored probe | negative | 0.867 | 0.992 | 0.790–0.809 | 0.310 |
| 3 | battery | unlabelled Amazon pilot | neutral | 1.000 | 0.994 | 0.642–0.697 | 0.241 |
| 4 | screen | unlabelled Amazon pilot | negative | 0.652 | 0.969 | 0.844–0.850 | 0.119 |
| 5 | price | unlabelled Amazon pilot | negative | 1.000 | 0.999 | 0.731–0.770 | 0.103 |
| 6 | fit | unlabelled Amazon pilot | negative | 0.733 | 0.906 | 0.714–0.744 | 0.207 |
| 7 | quality | unlabelled Amazon pilot | positive | 1.000 | 0.997 | 0.919–0.928 | 0.004 |
| 8 | shipping | unlabelled Amazon pilot | positive | 0.800 | 0.995 | 0.879–0.888 | 0.193 |

Largest LIME discrepancy at the original sentence: 31.9 percentage points, for aspect case. Reasonable local R² and stable highlighted words do not guarantee a faithful approximation at the original input. Treat those LIME explanations cautiously; they are not exact probability decompositions.

Maximum SHAP reconstruction error: 0.00e+00. SHAP additivity is a numerical consistency check, not evidence of correctness or causal faithfulness. The original verified ABSA model SHA-256 is `f411e9a00e96ad2335a70f2c8f0f15bb656d9d97f31e2b5d426e41de2ec6d9d8`.

The HTML report below includes the actual Amazon sentences. JSON evidence records every seed, attribution, probability, fidelity value and strict restoration audit. No predictions are presented as human-verified.
