"""Verify the corrected saved sentiment comparison and checkpoint audits."""
from pathlib import Path
import csv
import hashlib
import json
import math

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'reports/kaggle-original/notebook-2-v3'
audits = json.loads((SOURCE / 'checkpoint_restore_audits.json').read_text())
assert len(audits) == 3
for audit, prefix, keys, renamed in zip(audits,
        ['bert_checkpoints/', 'bertbase_checkpoints/', 'robertabase_checkpoints/'],
        [104, 201, 201], [2, 50, 50]):
    assert audit['checkpoint'].startswith(prefix)
    assert audit['strict_restore'] is True
    assert audit['tensor_keys_restored'] == keys
    assert len(audit['legacy_keys_renamed']) == renamed
    assert 0 <= audit['selected_validation_metric'] <= 1
with (SOURCE / 'model_comparison.csv').open(newline='') as handle:
    rows = list(csv.DictReader(handle))
test = [row for row in rows if row['split'] == 'test']
assert len(test) == 7 and len({row['model'] for row in test}) == 7
metrics = json.loads((SOURCE / 'metrics.json').read_text())
recovery_path = ROOT/'reports/kaggle-original/latest_model_recovery.json'
recovered = []
if recovery_path.exists():
    recovered = [item for item in json.loads(recovery_path.read_text())['files']
                 if item['path'].startswith('models/notebook-2-v3/distilbert-sentiment/')]
local_recovered = len(recovered) == 4 and all(
    (ROOT/item['path']).is_file() and
    hashlib.sha256((ROOT/item['path']).read_bytes()).hexdigest() == item['sha256']
    for item in recovered)
for row in rows:
    saved = metrics[f"{row['model']} ({row['split']})"]
    for field in ['accuracy', 'macro_f1', 'f1_negative', 'f1_neutral', 'f1_positive']:
        value = float(row[field])
        assert math.isfinite(value) and 0 <= value <= 1
        assert abs(value - saved[field]) <= 0.000051
record = {'source': 'https://www.kaggle.com/code/pranavkumar2007/shop-wise-ai-2',
          'version': 3, 'kernel_version_id': 356929287, 'successful': True,
          'runtime_seconds': 13656.9, 'strict_checkpoint_audits_passed': True,
          'test_models': 7, 'metrics_csv_consistent': True,
          'latest_weights_recovered_locally': local_recovered,
          'files': [{'name': name, 'bytes': (SOURCE/name).stat().st_size,
                     'sha256': hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()}
                    for name in ['checkpoint_restore_audits.json', 'metrics.json', 'model_comparison.csv']]}
(ROOT/'reports/notebook2_v3_validation.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8')
table = '\n'.join(f"| {r['model']} | {100*float(r['accuracy']):.2f}% | {float(r['macro_f1']):.4f} |"
                  for r in sorted(test, key=lambda r: float(r['macro_f1']), reverse=True))
(ROOT/'reports/NOTEBOOK_2_VERSION_3_RESULTS.md').write_text(f'''# Corrected sentiment comparison: notebook 2 version 3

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
{table}

RoBERTa leads both metrics. All models use the same 60,000-review test set;
labels are derived from star ratings. Classical models train on 480,000
reviews; transformers train on a 100,000-review sample. This single run does
not establish statistical significance or a controlled equal-budget
architecture comparison. Neutral sentiment and domain transfer remain
limitations. Downloading scores is not an independent local reproduction.

Local version 3 sentiment weights recovered: **{local_recovered}**. The
recovery manifest preserves their pinned source and SHA-256 hashes. Notebook 3 version 3's
overall-sentiment error analysis and notebook 4 version 1's results also use
the earlier sentiment model. Preserve the corrected version 3 weights and
refresh those dependent results before presenting them as the corrected
pipeline. The ABSA model's own independent test evaluation remains valid;
it does not need retraining just because the sentiment model changed.
App development is excluded from project scope.

Source: [Notebook 2](https://www.kaggle.com/code/pranavkumar2007/shop-wise-ai-2).
''', encoding='utf-8')
print(json.dumps(record, indent=2))
