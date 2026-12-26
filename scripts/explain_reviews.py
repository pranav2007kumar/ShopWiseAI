"""Run real SHAP/LIME explanations offline and export a teacher-facing report."""
from pathlib import Path
import argparse
import csv
import html
import importlib.metadata
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
if (ROOT/'.runtime-xai').exists(): sys.path.insert(0,str(ROOT/'.runtime-xai'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from src.explainability import TransformerExplainer


def render_report(records, destination):
    panels=[]
    for index,record in enumerate(records):
        sections=[]
        for method in ['shap','lime']:
            if method not in record: continue
            details=record[method]
            features=sorted([f for f in details['features'] if f['token'].strip() and abs(f['weight'])>1e-8],
                            key=lambda f:abs(f['weight']),reverse=True)[:12]
            scale=max([abs(f['weight']) for f in features],default=1) or 1
            bars=''.join(f'<tr><td>{html.escape(f["token"])}</td><td><div style="width:{abs(f["weight"])/scale*100:.1f}%;height:13px;background:{"#167866" if f["weight"]>=0 else "#C34F59"}"></div></td><td>{f["weight"]:+.4f}</td></tr>' for f in features)
            note=(f'Maximum reconstruction error: {max(abs(x) for x in details["additivity_residual"]):.2e}. Baseline + all contributions reconstructs each class probability.'
                  if method=='shap' else f'Local surrogate R²: {details["local_r_squared"]:.3f}. Surrogate probability: {details["surrogate_prediction"]:.3f}. Difference from original: {details["original_prediction_residual"]:+.3f}.')
            sections.append(f'<div><h3>{method.upper()}</h3><p class="small">{html.escape(details["method"])}</p><table><thead><tr><th>Token / word</th><th>Relative contribution</th><th>Weight</th></tr></thead><tbody>{bars}</tbody></table><p class="small">{html.escape(note)}</p></div>')
        probabilities=' · '.join(f'{label}: {value:.1%}' for label,value in record['probabilities'].items())
        task='Overall review sentiment' if record['task']=='sentiment' else f'Feature sentiment — fixed aspect: {record["fixed_aspect"]}'
        caution=''
        if record['task']=='absa' and record['fixed_aspect']=='case' and record['predicted_class']=='negative' and record['text']=='The case fits perfectly, but the charger does not work.':
            caution='<p><b>Model limitation:</b> the sentence praises the case, but the model predicts negative for it. This example exposes possible confusion between the case and charger opinions; it is not presented as a correct classification.</p>'
        panels.append(f'<section id="example-{index+1}"><h2>{index+1}. {html.escape(task)}</h2><blockquote>{html.escape(record["text"])}</blockquote><p><b>Explained prediction: {record["explained_class"]}</b></p><p class="small">{html.escape(probabilities)}</p>{caution}<div class="columns">'+''.join(sections)+'</div></section>')
    document='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ShopWiseAI — SHAP and LIME</title>
<style>body{font:16px/1.6 Arial,sans-serif;background:#F3F6FB;color:#19304A;margin:0}main{max-width:1120px;margin:auto;padding:30px 22px}h1{font-size:36px;margin-bottom:0}section{background:white;border:1px solid #DDE5EF;border-radius:12px;padding:24px;margin:22px 0}.columns{display:grid;grid-template-columns:1fr 1fr;gap:30px}blockquote{margin:14px 0;padding:14px 18px;background:#EEF3FB;border-left:4px solid #3466AF}.small{font-size:14px;color:#52677F}table{width:100%;border-collapse:collapse;font-size:14px}th{text-align:left;background:#203E65;color:white;padding:9px}td{padding:9px;border-bottom:1px solid #E3EAF2}td:nth-child(2){width:42%}td:last-child{text-align:right;font-family:monospace}a{color:#225AAA}@media(max-width:800px){.columns{grid-template-columns:1fr}}</style>
<main><h1>ShopWiseAI: SHAP and LIME explanations</h1><p>Real attributions from the saved DistilBERT models. Demonstration sentences illustrate model behaviour; they are not a new accuracy benchmark.</p>
<section><h2>How to read the explanation</h2><p>Green contributions push toward the displayed class. Red contributions push away from it. When the explained class is negative, green supports a negative prediction.</p><p>SHAP uses hierarchical text-token coalitions (Partition/Owen values) and reports probability contributions. LIME fits a local approximation using masked, position-specific words. Their weights use different explanation schemes and should not be treated as interchangeable.</p><p>For aspect explanations, the aspect term stays fixed while only the sentence is perturbed. The subject is the model's class probability, not the final product verdict. Explanations depend on masking and sampling, do not prove causality or correctness, and probabilities are not calibrated confidence.</p></section>
'''+''.join(panels)+'''<section><h2>Methods and saved evidence</h2><p>The JSON contains full attributions for SHAP, local LIME weights, reconstruction checks, surrogate fidelity, model hashes and settings. Existing classification scores are unchanged.</p><p><a href="https://shap.readthedocs.io/en/latest/generated/shap.PartitionExplainer.html">SHAP method documentation</a> · <a href="https://lime-ml.readthedocs.io/en/latest/lime.html#module-lime.lime_text">LIME documentation</a></p></section></main></html>'''
    destination.write_text(document,encoding='utf-8')


def render_plots(records, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for index,record in enumerate(records):
        methods=[method for method in ['shap','lime'] if method in record]
        figure, axes=plt.subplots(1,len(methods),figsize=(12,5),squeeze=False)
        for axis,method in zip(axes[0],methods):
            features=sorted([f for f in record[method]['features'] if f['token'].strip() and abs(f['weight'])>1e-8],
                            key=lambda f:abs(f['weight']),reverse=True)[:10]
            features.reverse()
            labels=[f"{f['token'].strip()} [{f['index']}]" for f in features]
            weights=[f['weight'] for f in features]
            axis.barh(labels,weights,color=['#167866' if weight>=0 else '#C34F59' for weight in weights])
            axis.axvline(0,color='#68788E',linewidth=.8)
            axis.spines[['top','right','left']].set_visible(False)
            axis.set_axisbelow(True)
            axis.grid(axis='x',alpha=.2)
            axis.set_xlabel('Probability contribution' if method=='shap' else 'Local surrogate coefficient')
            axis.set_title('Partition SHAP' if method=='shap' else f"LIME (local R² = {record['lime']['local_r_squared']:.3f})")
        context=f" | fixed aspect: {record['fixed_aspect']}" if record['fixed_aspect'] else ''
        figure.suptitle(f"Explained class: {record['explained_class']}{context}\n{record['text']}",fontsize=12,fontweight='bold')
        figure.text(.5,.015,'Green pushes toward the displayed class; red pushes away. Demonstration, not a correctness or causality test.',ha='center',fontsize=9,color='#52677F')
        figure.tight_layout(rect=[0,.05,1,.88])
        figure.savefig(output/f'example-{index+1}-SHAP-LIME.png',dpi=180,bbox_inches='tight',facecolor='white')
        plt.close(figure)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--text')
    parser.add_argument('--task',choices=['sentiment','absa'],default='sentiment')
    parser.add_argument('--aspect')
    parser.add_argument('--method',choices=['shap','lime','both'],default='both')
    parser.add_argument('--max-evals',type=int,default=128)
    parser.add_argument('--lime-samples',type=int,default=512)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'reports/explainability')
    args=parser.parse_args()
    import torch
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    examples=[{'task':args.task,'text':args.text,'aspect':args.aspect}] if args.text else [
        {'task':'sentiment','text':'The case fits perfectly and feels sturdy.','aspect':None},
        {'task':'sentiment','text':'The charger does not work and gets very hot.','aspect':None},
        {'task':'absa','text':'The case fits perfectly, but the charger does not work.','aspect':'case'},
        {'task':'absa','text':'The case fits perfectly, but the charger does not work.','aspect':'charging'}]
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    engines={}
    records=[]
    started=time.perf_counter()
    recovery=json.loads((ROOT/'reports/kaggle-original/latest_model_recovery.json').read_text())
    hashes={item['path']:item['sha256'] for item in recovery['files']}
    for i,example in enumerate(examples):
        task=example['task']
        if task not in engines:
            print(f'Loading trained {task} model strictly offline...',flush=True)
            engines[task]=TransformerExplainer(task,device='cpu')
            relative=engines[task].model_dir.relative_to(ROOT).as_posix()+'/model.safetensors'
            digest=engines[task].weights_sha256()
            if digest!=hashes[relative]: raise RuntimeError('Model differs from its verified recovery hash')
            engines[task].verified_hash=digest
        print(f'Explaining example {i+1}/{len(examples)}: {task}, aspect={example["aspect"]}',flush=True)
        record=engines[task].explain(example['text'],aspect=example['aspect'],method=args.method,
                                   max_evals=args.max_evals,lime_samples=args.lime_samples)
        record['weights_sha256']=engines[task].verified_hash
        record['example_type']='Demonstration sentence; not a benchmark observation'
        records.append(record)
        (output/f'example-{i+1}.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
        print(f"Completed: {record['predicted_class']}; "+
              (f"LIME R²={record['lime']['local_r_squared']:.3f}" if 'lime' in record else 'SHAP only'),flush=True)
    report={'examples':records,'device':'cpu','total_seconds':time.perf_counter()-started,
            'package_versions':{name:importlib.metadata.version(name) for name in ['shap','lime','torch','transformers']},
            'accuracy_scores_changed':False,
            'limitations':['Demonstration explanations only, not accuracy or causal validation.',
                           'SHAP and LIME depend on the chosen masking and perturbation distributions.',
                           'ABSA aspect term is fixed, not attributed.',
                           'LIME R² is local surrogate fidelity, not model accuracy.']}
    (output/'explanations.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    render_report(records,output/'ShopWiseAI-SHAP-LIME.html')
    render_plots(records,output)
    with (output/'attributions.csv').open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=['example','task','aspect','explained_class','method','index','token','weight'])
        writer.writeheader()
        for i,record in enumerate(records):
            for method in ['shap','lime']:
                for feature in record.get(method,{}).get('features',[]):
                    writer.writerow({'example':i+1,'task':record['task'],'aspect':record['fixed_aspect'],
                        'explained_class':record['explained_class'],'method':method,
                        **{key:feature[key] for key in ['index','token','weight']}})
    print(f'Saved real explanations and HTML report to {output}',flush=True)


if __name__=='__main__': main()
