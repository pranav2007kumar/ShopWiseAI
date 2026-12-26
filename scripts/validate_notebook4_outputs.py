"""Validate the saved notebook 4 product exports against the original test data."""
from pathlib import Path
import hashlib
import json
import shutil
import argparse

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--version', type=int, choices=[2], default=2)
args = parser.parse_args()
SOURCE = ROOT / f'reports/kaggle-original/notebook-4-v{args.version}'
names = ['product_verdicts_test.csv', 'product_aspect_summary_test.csv']
verdicts, aspects = [pd.read_csv(SOURCE / name) for name in names]
reviews = pd.read_csv(ROOT / 'data/processed/reviews_test.csv', usecols=['parent_asin', 'rating', 'bert_text'])
assert len(reviews) == 60000 and reviews.parent_asin.nunique() == 200
assert reviews.groupby('parent_asin').size().eq(300).all()
assert len(verdicts) == 200 and verdicts.parent_asin.is_unique
assert set(verdicts.parent_asin) == set(reviews.parent_asin)
assert not aspects.duplicated(['parent_asin', 'aspect']).any()
assert set(aspects.parent_asin).issubset(set(verdicts.parent_asin))
columns = ['negative', 'neutral', 'positive', 'mentions']
values = aspects[columns].to_numpy()
assert np.isfinite(values).all() and (values >= 0).all()
assert (values == np.floor(values)).all()
assert aspects[['negative', 'neutral', 'positive']].sum(axis=1).eq(aspects.mentions).all()
assert int(aspects.mentions.sum()) == 78968
totals = aspects.groupby('parent_asin')[columns].sum().reindex(verdicts.parent_asin, fill_value=0)
assert np.array_equal(totals.mentions.to_numpy(), verdicts.mentions.to_numpy())
scores = ((totals.positive - totals.negative) / totals.mentions.replace(0, np.nan)).fillna(0)
assert np.allclose(scores.round(3), verdicts.score, atol=1e-12)
expected = np.where(scores >= .25, 'Recommended', np.where(scores < -.10, 'Avoid', 'Mixed'))
assert np.array_equal(expected, verdicts.verdict)
confidence = np.where(totals.mentions >= 30, 'High', np.where(totals.mentions >= 10, 'Medium', 'Low'))
assert np.array_equal(confidence, verdicts.confidence)
mean_stars = reviews.groupby('parent_asin').rating.mean().reindex(verdicts.parent_asin)
assert np.allclose(mean_stars, verdicts.mean_stars)
assert verdicts.score.between(-1, 1).all()
assert verdicts.share_positive_reviews.between(0, 1).all()
assert verdicts.summary.notna().all()
manifest = {
    'source': 'https://www.kaggle.com/code/pranavkumar2007/shop-wiseai-4',
    'version': args.version, 'kernel_version_id': 356920724 if args.version == 1 else 356996130,
    'saved_run_seconds': 576.1 if args.version == 1 else 645.4, 'validation_passed': True,
    'reviews': len(reviews), 'products': len(verdicts), 'reviews_per_product': 300,
    'aspect_rows': len(aspects), 'aspect_mentions': int(aspects.mentions.sum()),
    'verdict_counts': {str(k): int(v) for k, v in verdicts.verdict.value_counts().items()},
    'score_min': float(verdicts.score.min()), 'score_max': float(verdicts.score.max()),
    'spearman_score_mean_stars': float(verdicts.score.corr(verdicts.mean_stars, method='spearman')),
    'checks': ['Exact test-product coverage', 'Integer nonnegative aspect counts',
               'Mention sums', 'Scores and verdict bands recomputed from aspect counts',
               'Confidence bands recomputed', 'Mean stars recomputed from original reviews'],
    'limitations': ['Star agreement is a proxy, not human-verified recommendation accuracy.',
                    'Aspects use keyword matching; verdict thresholds are hand-selected.',
                    'Confidence bands describe evidence volume, not calibrated probabilities.'],
    'files': []}
if args.version == 2:
    provenance = json.loads((SOURCE/'input_provenance.json').read_text())
    assert [provenance[f'notebook_{i}_version'] for i in [1, 2, 3]] == [1, 3, 3]
    recovery = json.loads((ROOT/'reports/kaggle-original/latest_model_recovery.json').read_text())
    weights = {record['path']: record['sha256'] for record in recovery['files']}
    expected_folders = {'distilbert-sentiment': ('notebook-2-v3', 'notebook-2-v3'),
                        'distilbert-absa': ('notebook-3-v3', 'notebook-3-v3')}
    assert len(provenance['models']) == 2
    assert {m['folder'] for m in provenance['models']} == set(expected_folders)
    for model in provenance['models']:
        version_folder, report_folder = expected_folders[model['folder']]
        assert model['weights_sha256'] == weights[f"models/{version_folder}/{model['folder']}/model.safetensors"]
        original_audit = ROOT/'reports/kaggle-original'/report_folder/'checkpoint_restore_audits.json'
        assert model['audit_sha256'] == hashlib.sha256(original_audit.read_bytes()).hexdigest()
    ea = pd.read_csv(SOURCE/'error_analysis_predictions.csv', index_col=0)
    error = json.loads((SOURCE/'error_analysis_corrected.json').read_text())
    assert len(ea) == 10000 and ea.index.is_unique
    assert np.array_equal(ea.index, reviews.sample(10000, random_state=42).index)
    original = reviews.loc[ea.index]
    assert np.array_equal(ea.parent_asin, original.parent_asin)
    assert np.array_equal(ea.bert_text.fillna(''), original.bert_text.fillna(''))
    true = original.rating.map({1:'negative', 2:'negative', 3:'neutral', 4:'positive', 5:'positive'})
    assert np.array_equal(ea['true'], true)
    assert ea.baseline_pred.isin(['negative','neutral','positive']).all()
    assert ea.bert_pred.isin(['negative','neutral','positive']).all()
    base, bert = ea.baseline_pred.eq(ea['true']), ea.bert_pred.eq(ea['true'])
    groups = {'both_correct': base & bert, 'only_distilbert': ~base & bert,
              'only_baseline': base & ~bert, 'both_wrong': ~base & ~bert}
    for key, mask in groups.items():
        assert int(mask.sum()) == error[key]
    neg = ea.bert_text.fillna('').str.contains(r"\bnot\b|n't", case=False, regex=True)
    assert int(neg.sum()) == error['negation_reviews']
    for suffix, mask in [('with_negation', neg), ('without_negation', ~neg)]:
        assert abs(float(base[mask].mean()) - error[f'baseline_acc_{suffix}']) < 1e-12
        assert abs(float(bert[mask].mean()) - error[f'distilbert_acc_{suffix}']) < 1e-12
    full = json.loads((SOURCE/'sentiment_test_metrics.json').read_text())
    saved = pd.read_csv(ROOT/'reports/kaggle-original/notebook-2-v3/model_comparison.csv')
    selected = saved[(saved.model == 'DistilBERT') & (saved['split'] == 'test')].iloc[0]
    assert full['reviews'] == 60000
    assert abs(full['accuracy'] - selected.accuracy) < 1e-12
    assert abs(full['macro_f1'] - selected.macro_f1) < 1e-12
    examples = pd.read_csv(SOURCE/'negation_examples.csv')
    fixed = ea[neg & ~base & bert][['bert_text','true','baseline_pred','bert_pred']].head(8)
    assert np.array_equal(examples.to_numpy(), fixed.to_numpy())
    manifest.update(corrected_model_hashes_verified=True, error_analysis_recomputed=True,
                    full_sentiment_metrics_match_saved_v3=True, error_analysis=error,
                    sentiment_accuracy=full['accuracy'], sentiment_macro_f1=full['macro_f1'])
    names += ['input_provenance.json','sentiment_test_metrics.json','error_analysis_corrected.json',
              'error_analysis_predictions.csv','negation_examples.csv']
for name in names:
    source = SOURCE / name
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    target = ROOT / ('data/processed' if args.version == 1 else 'data/processed/notebook-4-v2') / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert hashlib.sha256(target.read_bytes()).hexdigest() == digest, f'Different existing file: {target}'
    else:
        shutil.copy2(source, target)
    manifest['files'].append({'name': name, 'bytes': source.stat().st_size, 'sha256': digest})
report_name = 'notebook4_validation.json' if args.version == 1 else 'notebook4_v2_validation.json'
(ROOT / 'reports' / report_name).write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
print(json.dumps(manifest, indent=2))
