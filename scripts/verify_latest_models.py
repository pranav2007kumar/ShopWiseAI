"""Strictly load recovered latest weights offline; reproduce the ABSA test score."""
from pathlib import Path
import json
import os
import sys

import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--sentiment-only', action='store_true')
args = parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
import torch
import pandas as pd
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from sklearn.metrics import accuracy_score, f1_score
from src.checkpoints import restore_classification_checkpoint

torch.set_num_threads(4)
records = []
tasks = [('notebook-2-v3/distilbert-sentiment', 'sentiment')]
if not args.sentiment_only:
    tasks.append(('notebook-3-v3/distilbert-absa', 'absa'))
for folder, task in tasks:
    path = ROOT / 'models' / folder
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    audit = restore_classification_checkpoint(model, path)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model.eval()
    examples = ['The case fits perfectly.', 'The case broke after one day.', 'The case is okay.']
    inputs = tokenizer(examples, ['case'] * 3 if task == 'absa' else None,
                       padding=True, truncation=True, max_length=128 if task == 'absa' else 192,
                       return_tensors='pt')
    with torch.inference_mode():
        predictions = model(**inputs).logits.argmax(dim=-1).tolist()
    record = {'path': folder, 'strict_restore': audit, 'device': 'cpu',
              'sanity_prediction_labels': [model.config.id2label[index] for index in predictions]}
    if task == 'absa':
        frame = pd.read_csv(ROOT / 'reports/kaggle-original/notebook-3-v3/absa_grouped_test.csv')
        predicted = []
        for start in range(0, len(frame), 16):
            batch = frame.iloc[start:start+16]
            inputs = tokenizer(batch.text.tolist(), batch.span.tolist(), padding=True,
                               truncation=True, max_length=128, return_tensors='pt')
            with torch.inference_mode():
                predicted.extend(model(**inputs).logits.argmax(dim=-1).tolist())
        accuracy = accuracy_score(frame.label_id, predicted)
        macro = f1_score(frame.label_id, predicted, average='macro')
        comparisons = pd.read_csv(ROOT / 'reports/kaggle-original/notebook-3-v3/absa_model_comparison.csv')
        saved = comparisons.loc[comparisons.model.str.startswith('DistilBERT')].iloc[0]
        matched = bool(abs(accuracy - saved.accuracy) < 1e-10 and abs(macro - saved.macro_f1) < 1e-10)
        record['independent_test'] = {'rows': len(frame), 'accuracy': accuracy,
                                      'macro_f1': macro, 'matches_saved_metrics': matched}
        if not matched:
            raise RuntimeError(f'ABSA test score differs from saved score: {record}')
    else:
        record['note'] = 'Corrected version 3: loading and three-example execution verified; full 60,000-review score not rerun locally. Saved strict best-checkpoint audits passed.'
    records.append(record)
    print(f'VERIFIED {folder}', flush=True)
    del model, tokenizer
(ROOT / 'reports/corrected_model_verification.json').write_text(
    json.dumps({'models': records}, indent=2) + '\n', encoding='utf-8')
