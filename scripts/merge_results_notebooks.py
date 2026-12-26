"""Combine executed notebooks 4–6 without changing their saved cells/outputs."""
from pathlib import Path
import argparse, copy, hashlib, json

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT/'results/notebooks'
NAMES=['ShopWiseAI-4-v2-executed.ipynb','ShopWiseAI-5-SHAP-LIME-executed.ipynb',
       'ShopWiseAI-6-Extended-validation-executed.ipynb']

def md(text):return {'cell_type':'markdown','metadata':{},'source':text.splitlines(keepends=True)}

def digest(cells):
    return hashlib.sha256(json.dumps(cells,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source-dir',type=Path,default=TARGET)
    args=parser.parse_args()
    source=[json.loads((args.source_dir/name).read_text(encoding='utf-8')) for name in NAMES]
    merged={'nbformat':4,'nbformat_minor':4,'metadata':copy.deepcopy(source[0]['metadata']),
        'cells':[md('''# ShopWiseAI — 4. Product results, SHAP/LIME and diagnostic evaluation

This notebook combines the saved results from the former notebooks **4, 5 and 6**.

1. **Product pipeline:** trained-model predictions, 200 product verdicts,
   report cards and corrected error analysis (Kaggle notebook 4 version 2).
2. **Explanations:** actual saved SHAP/LIME demonstrations and numerical checks.
3. **Diagnostics:** mixed-feature probes, five-seed explanation stability and
   preparation of the independent Amazon annotation pilot.

**Execution provenance:** Part A was executed on Kaggle; Parts B and C are
locally executed evidence displays of real saved experiments. Their original
code, execution counts and saved outputs are preserved. This is an assembly of
executed sections, not a newly executed single-kernel end-to-end run. Repeated
execution counts reflect their separate source runs. View the saved outputs
without rerunning training. Part A requires its original Kaggle inputs to rerun.
Extract the whole review package to rerun the local evidence-display sections.

Amazon aspect accuracy still requires independently completed human labels.
No AI-annotation results are included. App development is outside project scope.
''')]}
    titles=['Part A — Product results and corrected error analysis',
            'Part B — SHAP and LIME explanation evidence',
            'Part C — Mixed-feature diagnostics and explanation stability']
    records=[]
    for name,notebook,title in zip(NAMES,source,titles):
        merged['cells'].append(md('# '+title+'\n\nSaved executed section from `'+name+'`.\n'))
        start=len(merged['cells'])
        merged['cells'].extend(copy.deepcopy(notebook['cells']))
        saved=merged['cells'][start:]
        assert saved==notebook['cells']
        outputs=[o for c in saved if c['cell_type']=='code' for o in c.get('outputs',[])]
        records.append({'source_file':name,'sha256':hashlib.sha256((args.source_dir/name).read_bytes()).hexdigest(),
            'original_execution_context':'Kaggle notebook 4 v2' if name==NAMES[0] else 'Locally executed evidence display',
            'cell_start_index':start,'cell_count':len(saved),'preserved_cells_sha256':digest(saved),
            'output_blocks':len(outputs),'plot_outputs':sum('image/png' in o.get('data',{}) for o in outputs)})
    outputs=[o for c in merged['cells'] if c['cell_type']=='code' for o in c.get('outputs',[])]
    assert len(outputs)==sum(r['output_blocks'] for r in records)==31
    assert not any(o['output_type']=='error' for o in outputs)
    merged['metadata']['shopwise_merge']={'source_sections':records,'fresh_combined_execution':False,
        'source_cells_and_outputs_preserved':True}
    name='ShopWiseAI-4-Results-and-explainability-executed.ipynb'
    path=TARGET/name
    path.write_text(json.dumps(merged,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    roundtrip=json.loads(path.read_text(encoding='utf-8'))
    for r in records:
        cells=roundtrip['cells'][r['cell_start_index']:r['cell_start_index']+r['cell_count']]
        assert digest(cells)==r['preserved_cells_sha256']
    record={'file':name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
        'code_cells':sum(c['cell_type']=='code' for c in merged['cells']),
        'cells_with_outputs':sum(bool(c.get('outputs')) for c in merged['cells'] if c['cell_type']=='code'),
        'output_blocks':len(outputs),'plot_outputs':sum('image/png' in o.get('data',{}) for o in outputs),
        'error_outputs':0,'source_sections':records,'fresh_combined_execution':False,
        'source_cells_and_outputs_preserved':True}
    (TARGET/'merged_notebook_manifest.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps({k:v for k,v in record.items() if k!='source_sections'},indent=2))

if __name__=='__main__':main()
