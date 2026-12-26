"""Reconcile saved SHAP/LIME evidence without running models again."""
from pathlib import Path
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
folder=ROOT/'reports/explainability'
report=json.loads((folder/'explanations.json').read_text())
assert len(report['examples'])==4 and report['accuracy_scores_changed'] is False
recovery=json.loads((ROOT/'reports/kaggle-original/latest_model_recovery.json').read_text())
hashes={item['path']:item['sha256'] for item in recovery['files']}
checks=[]
for i,record in enumerate(report['examples'],start=1):
    version='notebook-2-v3/distilbert-sentiment' if record['task']=='sentiment' else 'notebook-3-v3/distilbert-absa'
    assert record['weights_sha256']==hashes[f'models/{version}/model.safetensors']
    assert record['strict_restore']['strict_restore'] is True
    assert record['strict_restore']['tensor_keys_restored']==104
    assert abs(sum(record['probabilities'].values())-1)<1e-6
    residual=[]
    for label_id,label in enumerate(record['class_order']):
        reconstructed=record['shap']['baseline'][label_id]+sum(f['all_class_weights'][label_id] for f in record['shap']['features'])
        residual.append(abs(reconstructed-record['probabilities'][label]))
    assert max(residual)<2e-5
    lime=record['lime']
    assert all(math.isfinite(feature['weight']) for feature in lime['features'])
    assert math.isfinite(lime['local_r_squared'])
    assert abs(lime['intercept']+sum(f['weight'] for f in lime['features'])-lime['surrogate_prediction'])<1e-8
    if record['task']=='absa': assert record['fixed_aspect'] and lime['aspect_perturbed'] is False
    checks.append({'example':i,'task':record['task'],'fixed_aspect':record['fixed_aspect'],
        'shap_maximum_reconstruction_error':max(residual),'lime_local_r_squared':lime['local_r_squared'],
        'weights_hash_verified':True,'strict_restore':True})
files=[]
for file in sorted(folder.iterdir()):
    if file.is_file() and file.name!='validation.json':
        files.append({'file':file.name,'bytes':file.stat().st_size,'sha256':hashlib.sha256(file.read_bytes()).hexdigest()})
(folder/'validation.json').write_text(json.dumps({'checks_passed':True,'examples':checks,'files':files},indent=2)+'\n',encoding='utf-8')
print('All four real explanations pass model identity, SHAP reconstruction and LIME surrogate reconciliation.')
