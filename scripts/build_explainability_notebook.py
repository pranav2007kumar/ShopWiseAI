"""Execute a notebook that verifies and displays the saved real explanations."""
from pathlib import Path
import hashlib
import json
import base64
import contextlib
import io

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results'
assert (ROOT/'reports/explainability/explanations.json').is_file()
def markdown(source):
    return {'cell_type':'markdown','metadata':{},'source':source.splitlines(keepends=True)}
def code(source):
    return {'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),
            'execution_count':None,'outputs':[]}
nb={'nbformat':4,'nbformat_minor':4,'metadata':{
    'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
    'language_info':{'name':'python','version':'3.13'},
    'execution_engine':'Local Python execution with stdout and PNG MIME capture'},'cells':[
    markdown('''# ShopWiseAI — SHAP and LIME explanation evidence

Real model attributions were computed offline by `scripts/explain_reviews.py`
using the corrected saved DistilBERT sentiment model and saved DistilBERT ABSA
model. This executed notebook loads those saved results, verifies SHAP
reconstruction, and displays the explanations. It does not retrain models or
claim a new accuracy benchmark. Demonstration sentences are labelled as such.
The display cells were executed locally in Python with stdout and PNG capture.

SHAP: Partition/Owen values over text tokens. LIME: a local regression over
masked, position-specific words. The ABSA aspect term remains fixed.
'''),
    code('''from pathlib import Path
import json

def display_png(filename):
    if '_capture_png' in globals():
        return _capture_png(filename)
    from IPython.display import display, Image
    display(Image(filename=str(filename)))

folder = next((p for p in [Path('reports/explainability'), Path('../explainability'), Path('explainability')] if (p/'explanations.json').is_file()), None)
assert folder is not None, 'Extract the full package with its explainability folder.'
report = json.loads((folder/'explanations.json').read_text(encoding='utf-8'))
print('Methods:', report['package_versions'])
print('Executed examples:', len(report['examples']))
print('Device:', report['device'])
print('Existing accuracy scores changed:', report['accuracy_scores_changed'])
'''),
    code('''for record in report['examples']:
    shap_result = record['shap']
    reconstructed = [shap_result['baseline'][i] + sum(f['all_class_weights'][i] for f in shap_result['features']) for i in range(3)]
    errors = [abs(reconstructed[i]-record['probabilities'][label]) for i,label in enumerate(record['class_order'])]
    assert max(errors) < 2e-5
    assert record['strict_restore']['strict_restore'] is True
    if record['task'] == 'absa':
        assert record['fixed_aspect'] and record['lime']['aspect_perturbed'] is False
    print(record['task'], record['fixed_aspect'], 'prediction:', record['predicted_class'],
          'SHAP maximum reconstruction error:', f'{max(errors):.2e}',
          'LIME local R-squared:', round(record['lime']['local_r_squared'], 3))
'''),
    code('''for index,record in enumerate(report['examples'], start=1):
    print(f"Example {index}: {record['task']}; fixed aspect: {record['fixed_aspect']}; explained class: {record['explained_class']}")
    print(record['text'])
    display_png(folder/f'example-{index}-SHAP-LIME.png')
'''),
    markdown('''## Interpretation and limitations

Green pushes toward the displayed class; red pushes away. A green contribution
for a negative explanation supports the negative prediction. SHAP and LIME
weights use different schemes and are not interchangeable. Surrogate R-squared
describes LIME fidelity, not model accuracy. Perturbations can create unnatural
text. Attribution does not prove correctness, causality, or genuine product
quality. These explanations concern individual model predictions; product
verdicts remain transparent rules over predicted aspect counts.

To generate new explanations in the project:
`python scripts/explain_reviews.py --text "The charger does not work."`

For an aspect: add `--task absa --aspect charging`.
''')]}
scope={'__name__':'__main__'}
counter=0
for cell in nb['cells']:
    if cell['cell_type']!='code': continue
    counter+=1
    cell['execution_count']=counter
    stdout=io.StringIO()
    outputs=cell['outputs']
    def flush():
        content=stdout.getvalue()
        if content:
            outputs.append({'output_type':'stream','name':'stdout','text':content})
            stdout.seek(0)
            stdout.truncate(0)
    def capture_png(filename):
        flush()
        outputs.append({'output_type':'display_data','metadata':{},
                        'data':{'image/png':base64.b64encode(Path(filename).read_bytes()).decode()}})
    scope['_capture_png']=capture_png
    with contextlib.redirect_stdout(stdout):
        exec(compile(''.join(cell['source']),'explainability_evidence_cell','exec'),scope)
    flush()
target=OUT/'notebooks/ShopWiseAI-5-SHAP-LIME-executed.ipynb'
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
assert not any(o['output_type']=='error' for c in nb['cells'] if c['cell_type']=='code' for o in c.get('outputs',[]))
outputs=[o for cell in nb['cells'] if cell['cell_type']=='code' for o in cell.get('outputs',[])]
manifest={'file':target.name,'source':'Locally executed notebook reviewing real saved attribution evidence',
          'execution_engine':nb['metadata']['execution_engine'],
          'cells_with_outputs':sum(bool(c.get('outputs')) for c in nb['cells'] if c['cell_type']=='code'),
          'output_blocks':len(outputs),'plot_outputs':sum('image/png' in o.get('data',{}) for o in outputs),
          'error_outputs':0,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
(target.parent/'local_explainability_notebook_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print(f'Saved executed explanation-evidence notebook: {target.name}')
