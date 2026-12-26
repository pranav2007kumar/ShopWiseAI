"""Reconcile real experiment outputs and build a readable report/evidence notebook."""
from pathlib import Path
import base64, contextlib, hashlib, html, io, itertools, json, math, shutil, statistics
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/extended-validation'
OUT=ROOT/'results'

def main():
    stability=json.loads((SOURCE/'stability_results.json').read_text())
    probes=json.loads((SOURCE/'mixed_aspect_diagnostics.json').read_text())
    items=json.loads((SOURCE/'annotation_items.json').read_text(encoding='utf-8'))
    assert len(items)==200 and len({r['id'] for r in items})==200
    token_budget=json.loads((SOURCE/'annotation_token_budget.json').read_text())
    assert len(token_budget['pairs'])==200 and token_budget['over_limit']==0
    assert len(stability['examples'])==8
    assert stability['strict_restore']['strict_restore'] is True
    errors=[]
    detailed=[]
    for example in stability['examples']:
        runs=example['runs'];assert len(runs)==5
        assert {r['lime']['seed'] for r in runs}==set(stability['seeds'])
        assert len({r['predicted_class'] for r in runs})==1
        for r in runs:
            l=r['lime'];assert l['aspect_perturbed'] is False
            assert r['fixed_aspect']==example['aspect']
            assert abs(l['intercept']+sum(f['weight'] for f in l['features'])-l['surrogate_prediction'])<1e-6
        s=example['shap'];values=s['shap']
        for i,label in enumerate(s['class_order']):
            errors.append(abs(values['baseline'][i]+sum(f['all_class_weights'][i] for f in values['features'])-s['probabilities'][label]))
        sets=[set(f['index'] for f in sorted(r['lime']['features'],key=lambda f:abs(f['weight']),reverse=True)[:5]) for r in runs]
        score=sum(len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2))/10
        assert abs(score-example['stability']['mean_top5_jaccard'])<1e-10
        vectors=[{f['index']:f['weight'] for f in r['lime']['features']} for r in runs]
        names={f['index']:f['token'] for r in runs for f in r['lime']['features']}
        cosines=[]
        for a,b in itertools.combinations(vectors,2):
            denominator=math.sqrt(sum(v*v for v in a.values())*sum(v*v for v in b.values()))
            if denominator: cosines.append(sum(a.get(k,0)*b.get(k,0) for k in set(a)|set(b))/denominator)
        detail={'aspect':example['aspect'],'text':example['text'],
            'mean_coefficient_cosine':statistics.mean(cosines) if cosines else None,
            'word_variation':[{'index':k,'token':names[k],
                'mean_weight':statistics.mean(v.get(k,0) for v in vectors),
                'weight_std':statistics.pstdev(v.get(k,0) for v in vectors),
                'selection_count':sum(k in v for v in vectors)} for k in sorted(names)]}
        detailed.append(detail)
    assert max(errors)<2e-5
    validation={'checks_passed':True,'annotation_items':200,'diagnostic_probes':len(probes['examples']),
        'lime_runs':40,'shap_runs':8,'max_shap_reconstruction_error':max(errors),
        'human_labels_available':False,'amazon_accuracy_measured':False,
        'annotation_inputs_over_token_limit':token_budget['over_limit'],
        'weights_sha256':stability['weights_sha256']}
    (SOURCE/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
    (SOURCE/'stability_detailed_summary.json').write_text(json.dumps({'examples':detailed,
        'coefficient_scope':'Signed LIME coefficients aligned by word position. A feature omitted by the sparse explanation is represented by zero. Cosine describes normalized vector similarity, not prediction accuracy.'},indent=2)+'\n')
    lines=['# ShopWiseAI: Amazon validation and explanation stability','',
        '## 1. Human evaluation — ready for labelling', '',
        f"Prepared 200 real Amazon sentence/aspect pairs: 17 each for the first eight aspects and 16 each for the other four. Sampling uses seed 42, deduplicates sentence/aspect pairs, and restricts sentences to 5–55 words. All inputs fit the model's 128-token budget (maximum {token_budget['max_tokens']}), including the paired aspect. This is a feature-balanced pilot, not an estimate of whole-dataset accuracy.", '',
        'Open **Label-Amazon-aspects.html**, read the named feature, choose a label and click Next. Your progress stays in this browser. Click **Download my labels** when done, and provide that JSON file for scoring. Model answers are deliberately hidden. The source item list records review row and product ID, without customer IDs.', '',
        'Use positive, negative or neutral for three-class scoring. Use mixed for both praise and complaint about the same feature; not_applicable for lexicon false matches; unclear for insufficient context. These last categories are reported separately, not forced into a sentiment class. Overall stars are not feature gold labels.', '',
        'Amazon feature accuracy is **pending human labels**. To score: `python scripts/evaluate_human_aspects.py <downloaded-labels.json>`. Ideally ask a second person to independently label a subset and resolve disagreements before reporting gold accuracy.', '',
        '## 2. Mixed-feature diagnostic probes', '',
        'These are authored tests with explicit expected interpretations. They measure these sentences only; they do not replace independent Amazon labels. Models, verdict rules and original benchmark scores remain unchanged.', '',
        '| Sentence | Aspect | Authored expectation | Model prediction | Matches expectation? |',
        '|---|---|---|---|---|']
    for r in probes['examples']:
        lines.append(f"| {r['text']} | {r['aspect']} | {r['authored_expectation']} | {r['prediction']} | {'Yes' if r['prediction']==r['authored_expectation'] else 'No'} |")
    case_probes=[r for r in probes['examples'] if r['aspect']=='case']
    failures=[r for r in probes['examples'] if r['prediction']!=r['authored_expectation']]
    lines += ['',f"{len(failures)} of the {len(probes['examples'])} authored probes disagree with the expected interpretation. This small designed test is not Amazon accuracy.", '',
        f"For the praised case, negative probability is {case_probes[0]['probabilities']['negative']:.1%} in the isolated clause, {case_probes[1]['probabilities']['negative']:.1%} with the charger complaint, and {case_probes[2]['probabilities']['negative']:.1%} with reversed clause order.", '',
        'The battery/screen pair also produces a negative battery prediction despite praise for battery life. Even the isolated battery praise is labelled neutral. This suggests both mixed-feature interference and difficulty interpreting some transferred feature opinions in these probes; attribution alone cannot identify the training cause.', '',
        'Comparing the isolated sentence, mixed sentence and reversed clause order tests sensitivity to other feature opinions. A changed prediction is observational evidence under these edits; it does not establish a general causal mechanism. Clause splitting could lose negation or context and is not deployed as a fix without a human-labelled evaluation.', '',
        '## 3. LIME stability and broader SHAP evidence', '',
        'Eight ABSA examples: two authored mixed-aspect probes and six real unlabelled Amazon sentences. LIME uses five seeds (7, 21, 42, 84, 123), 512 masked samples per seed, and up to 12 features. SHAP uses 128 evaluations per example with the same fixed aspect. All 40 LIME fits and eight SHAP reconstructions are checked.', '',
        'Top-five Jaccard compares the positions of the five largest absolute word weights between every seed pair (1 = identical sets; 0 = no overlap). It does not compare weight magnitude or token order. Coefficient cosine compares signed weight vectors aligned by word position, with unselected features represented by zero (1 = same normalized vector). Per-word means, standard deviations and selection counts are saved separately. Local R² measures surrogate fit, not accuracy. These small local experiments cannot establish model-wide stability.', '',
        '| Example | Aspect | Source | Prediction | Mean top-five Jaccard | Mean coefficient cosine | Local R² range | Max surrogate probability error |',
        '|---|---|---|---|---:|---:|---:|---:|']
    for i,r in enumerate(stability['examples'],1):
        s=r['stability']
        cosine=detailed[i-1]['mean_coefficient_cosine']
        lines.append(f"| {i} | {r['aspect']} | {r['origin']} | {r['prediction']} | {s['mean_top5_jaccard']:.3f} | {cosine:.3f} | {s['min_local_r_squared']:.3f}–{s['max_local_r_squared']:.3f} | {s['max_absolute_surrogate_residual']:.3f} |")
    worst=max(stability['examples'],key=lambda r:r['stability']['max_absolute_surrogate_residual'])
    lines += ['',f"Largest LIME discrepancy at the original sentence: {worst['stability']['max_absolute_surrogate_residual']*100:.1f} percentage points, for aspect {worst['aspect']}. Reasonable local R² and stable highlighted words do not guarantee a faithful approximation at the original input. Treat those LIME explanations cautiously; they are not exact probability decompositions.", '',
        f"Maximum SHAP reconstruction error: {max(errors):.2e}. SHAP additivity is a numerical consistency check, not evidence of correctness or causal faithfulness. The original verified ABSA model SHA-256 is `{stability['weights_sha256']}`.", '',
        'The HTML report below includes the actual Amazon sentences. JSON evidence records every seed, attribution, probability, fidelity value and strict restoration audit. No predictions are presented as human-verified.', '']
    report='\n'.join(lines)
    (SOURCE/'EXTENDED_VALIDATION.md').write_text(report,encoding='utf-8')
    # A dependency-free readable companion to the full machine-readable evidence.
    sections=[]
    in_table=False
    for line in lines:
        if not line.startswith('|') and in_table:
            sections.append('</tbody></table></div>');in_table=False
        if line.startswith('### '): sections.append('<h3>'+html.escape(line[4:])+'</h3>')
        elif line.startswith('## '): sections.append('<h2>'+html.escape(line[3:])+'</h2>')
        elif line.startswith('# '): sections.append('<h1>'+html.escape(line[2:])+'</h1>')
        elif line.startswith('|'):
            cells=[c.strip() for c in line.strip('|').split('|')]
            if all(set(c)<=set('-: ') for c in cells):continue
            if not in_table:
                sections.append('<div class="table"><table><thead><tr>'+''.join('<th>'+html.escape(c)+'</th>' for c in cells)+'</tr></thead><tbody>');in_table=True
            else: sections.append('<tr>'+''.join('<td>'+html.escape(c)+'</td>' for c in cells)+'</tr>')
        elif line: sections.append('<p>'+html.escape(line)+'</p>')
    for i,r in enumerate(stability['examples'],1):
        sections.append(f'<section><h3>Explanation {i}: {html.escape(r["aspect"])}</h3><blockquote>{html.escape(r["text"])}</blockquote><p>Source: {html.escape(r["origin"])}; model prediction: {r["prediction"]}.</p></section>')
    for name in ['Mixed-aspect-diagnostic.png','LIME-stability.png']:
        if (SOURCE/name).exists():sections.append(f'<section><img src="{name}" style="width:100%" alt="Measured diagnostic results"></section>')
    document='<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ShopWiseAI extended validation</title><style>body{font:16px/1.6 Arial;color:#21344e;background:#f5f7fb;max-width:1200px;margin:auto;padding:30px}.table{overflow:auto}table{border-collapse:collapse;background:white;width:100%;font-size:14px}th{background:#213e65;color:white;text-align:left}th,td{padding:12px;border-bottom:1px solid #d8e1ed}section{background:white;padding:20px;margin:15px 0;border-radius:12px}blockquote{border-left:4px solid #3468a9;padding:15px;background:#edf3fc}</style>'+''.join(sections)+'</html>'
    (SOURCE/'Extended-validation.html').write_text(document,encoding='utf-8')
    target=OUT/'extended-validation';target.mkdir(exist_ok=True)
    for path in SOURCE.iterdir():
        if path.is_file():shutil.copy2(path,target/path.name)
    for name in ['extend_validation.py','evaluate_human_aspects.py','report_extended_validation.py','plot_extended_validation.py']:
        (target/'source').mkdir(exist_ok=True);shutil.copy2(ROOT/'scripts'/name,target/'source'/name)
    source="""from pathlib import Path
import json
folder=next(p for p in [Path('reports/extended-validation'),Path('../extended-validation'),Path('extended-validation')] if (p/'validation.json').exists())
validation=json.loads((folder/'validation.json').read_text())
assert validation['checks_passed']
print(json.dumps(validation,indent=2))
probes=json.loads((folder/'mixed_aspect_diagnostics.json').read_text())
print('\\nAuthored probes — not a human-labelled Amazon benchmark:')
for r in probes['examples']:
    print(r['aspect'],r['authored_expectation'],'->',r['prediction'],'|',r['text'])
stability=json.loads((folder/'stability_results.json').read_text())
print('\\nFive-seed explanation experiments:')
for r in stability['examples']:
    print(r['aspect'],r['text'],r['stability'])
"""
    stream=io.StringIO()
    with contextlib.redirect_stdout(stream):exec(compile(source,'extended_evidence','exec'),{})
    notebook={'nbformat':4,'nbformat_minor':4,'metadata':{'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},'execution_engine':'Local Python stdout capture; reads actual saved experiment evidence'},'cells':[
        {'cell_type':'markdown','metadata':{},'source':['# ShopWiseAI — extended validation evidence\n\nThis locally executed notebook reviews real model experiments. It does not retrain or recompute explanations. Human Amazon accuracy remains pending independent labels.\n']},
        {'cell_type':'code','metadata':{},'source':source.splitlines(keepends=True),'execution_count':1,'outputs':[{'output_type':'stream','name':'stdout','text':stream.getvalue()}]}]}
    if (SOURCE/'LIME-stability.png').exists():
        plot_source="def display_png(filename):\n    if '_capture_png' in globals():\n        return _capture_png(filename)\n    from IPython.display import display, Image\n    display(Image(filename=str(filename)))\nfor name in ['Mixed-aspect-diagnostic.png','LIME-stability.png']:\n    display_png(folder/name)\n"
        notebook['cells'].append({'cell_type':'code','metadata':{},'source':plot_source.splitlines(keepends=True),'execution_count':2,'outputs':[]})
        def display_image(filename):
            notebook['cells'][-1]['outputs'].append({'output_type':'display_data','metadata':{},'data':{'image/png':base64.b64encode(Path(filename).read_bytes()).decode()}})
        exec(compile(plot_source,'extended_plot_display','exec'),{'folder':SOURCE,'_capture_png':display_image})
    path=OUT/'notebooks/ShopWiseAI-6-Extended-validation-executed.ipynb'
    path.write_text(json.dumps(notebook,indent=1)+'\n',encoding='utf-8')
    outputs=[o for c in notebook['cells'] if c['cell_type']=='code' for o in c['outputs']]
    assert not any(o['output_type']=='error' for o in outputs)
    (path.parent/'extended_validation_notebook_manifest.json').write_text(json.dumps({'file':path.name,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'source':'Local evidence display; original Kaggle notebooks unchanged','error_outputs':0,
        'output_blocks':len(outputs),'plot_outputs':sum('image/png' in o.get('data',{}) for o in outputs),
        'cells_with_outputs':sum(bool(c.get('outputs')) for c in notebook['cells'] if c['cell_type']=='code')},indent=2)+'\n')
    print(json.dumps(validation,indent=2))

if __name__=='__main__':main()
