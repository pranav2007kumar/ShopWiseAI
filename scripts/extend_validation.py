"""Prepare blinded human evaluation and run offline diagnostic experiments.

Diagnostic expectations are authored examples, never Amazon gold labels.
"""
from pathlib import Path
import csv, hashlib, itertools, json, os, random, re, sys, time
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'.runtime-xai'), str(ROOT)]
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
OUT = ROOT/'reports/extended-validation'
OUT.mkdir(parents=True, exist_ok=True)
from src.aspects import ASPECT_LEXICON, extract_aspect_spans


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def prepare():
    rng = random.Random(42)
    pools = {a: [] for a in ASPECT_LEXICON}
    seen = set()
    with (ROOT/'data/processed/reviews_test.csv').open(encoding='utf-8-sig', newline='') as f:
        for index, row in enumerate(csv.DictReader(f)):
            for pair in extract_aspect_spans(row['bert_text']):
                sentence = pair['sentence']
                key = (sentence.casefold(), pair['aspect'])
                if key in seen or not 5 <= len(sentence.split()) <= 55: continue
                seen.add(key)
                pools[pair['aspect']].append({'review_row':index, 'product_id':row['parent_asin'],
                    'product_title':row['product_title'], **pair})
    selected = []
    for i, (aspect, pool) in enumerate(pools.items()):
        quota = 17 if i < 8 else 16
        assert len(pool) >= quota, aspect
        selected += rng.sample(pool, quota)
    rng.shuffle(selected)
    for i, row in enumerate(selected): row['id'] = f'A{i+1:03d}'
    assert len(selected) == 200
    save('annotation_items.json', selected)
    save('sampling.json', {'seed':42, 'source':'data/processed/reviews_test.csv',
        'source_sha256':hashlib.sha256((ROOT/'data/processed/reviews_test.csv').read_bytes()).hexdigest(),
        'eligible_unique_pairs_per_aspect':{a:len(p) for a,p in pools.items()},
        'selected_per_aspect':{a:sum(r['aspect']==a for r in selected) for a in pools},
        'design':'Aspect-stratified pilot; 5–55 whitespace words; duplicate sentence/aspect pairs removed. Not prevalence-weighted or representative of all reviews.',
        'gold_labels_available':False, 'model_predictions_hidden_from_annotator':True})
    # Portable annotation form: no server, no model answers, downloadable labels.
    data = json.dumps(selected, ensure_ascii=False).replace('<', '\\u003c')
    template = '''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ShopWiseAI human annotation</title>
<style>body{font:17px/1.6 Arial;background:#f1f5fa;color:#21344e;margin:auto;max-width:900px;padding:25px}section{background:white;padding:25px;border-radius:15px;margin:18px 0}button,select,input{font:inherit;padding:10px;margin:5px}blockquote{border-left:4px solid #3468a9;padding:18px;background:#eef4fc}small{color:#52677f}</style>
<h1>Check Amazon feature sentiment</h1><p>Read only the named feature. Do not use the overall star rating. The model's answers are hidden.</p>
<p><b>Positive:</b> praise. <b>Negative:</b> complaint. <b>Neutral:</b> mentioned without a clear opinion. <b>Mixed:</b> both praise and complaint about this same feature. <b>Not applicable:</b> this feature is not actually mentioned. <b>Unclear:</b> insufficient context.</p>
<p>Example: “The case fits well, but the charger is broken.” Case = positive; charging = negative. “The case is blue.” Case = neutral.</p>
<p>Your progress is saved in this browser. Export the labels before switching computers. You may leave and return; no GPU is needed.</p>
<button id="export">Download my labels</button><label>Resume from labels file <input type="file" id="import" accept=".json"></label>
<section><p id="progress"></p><small id="product"></small><h2 id="aspect"></h2><blockquote id="sentence"></blockquote>
<select id="label"><option value="">Choose label</option><option>positive</option><option>negative</option><option>neutral</option><option>mixed</option><option>not_applicable</option><option>unclear</option></select>
<input id="note" placeholder="Optional reason"><p><button id="prev">Previous</button><button id="next">Next</button></p><p id="status"></p></section>
<script>const items=ITEM_DATA;let pos=0;const key='shopwise-annotation-200-v1';let labels={};try{labels=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}const $=id=>document.getElementById(id);
function show(){const r=items[pos];$('progress').textContent=`Item ${pos+1} / ${items.length} — ${Object.values(labels).filter(x=>x.label).length} labelled`;$('product').textContent=r.product_title;$('aspect').textContent='Feature: '+r.aspect;$('sentence').textContent=r.sentence;$('label').value=labels[r.id]?.label||'';$('note').value=labels[r.id]?.note||'';}
function keep(){labels[items[pos].id]={label:$('label').value,note:$('note').value};try{localStorage.setItem(key,JSON.stringify(labels));$('status').textContent='Progress saved in browser.'}catch(e){$('status').textContent='Browser storage unavailable. Download your labels now.'}}
$('label').onchange=keep;$('note').onchange=keep;$('prev').onclick=()=>{keep();pos=Math.max(0,pos-1);show()};$('next').onclick=()=>{keep();pos=Math.min(items.length-1,pos+1);show()};
$('export').onclick=()=>{keep();const blob=new Blob([JSON.stringify({schema:'shopwise-human-labels-v1',labels},null,2)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='ShopWiseAI-my-human-labels.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
$('import').onchange=async e=>{try{const v=JSON.parse(await e.target.files[0].text());if(v.schema!=='shopwise-human-labels-v1')throw Error('Wrong format');const valid=new Set(['','positive','negative','neutral','mixed','not_applicable','unclear']);const ids=new Set(items.map(x=>x.id));for(const [id,r]of Object.entries(v.labels)){if(!ids.has(id)||!valid.has(r.label))throw Error('Invalid item or label')}labels=v.labels;localStorage.setItem(key,JSON.stringify(labels));show()}catch(e){$('status').textContent='Cannot import: '+e.message}};show();</script></html>'''
    (OUT/'Label-Amazon-aspects.html').write_text(template.replace('ITEM_DATA', data),encoding='utf-8')
    return selected


def stability(runs):
    comparisons = []
    for left,right in itertools.combinations(runs,2):
        l = {f['index']:f['weight'] for f in left['lime']['features']}
        r = {f['index']:f['weight'] for f in right['lime']['features']}
        top = lambda v:set(sorted(v,key=lambda k:abs(v[k]),reverse=True)[:5])
        lt,rt = top(l),top(r)
        common = set(l)&set(r)
        comparisons.append({'seeds':[left['lime']['seed'],right['lime']['seed']],
            'top5_jaccard':len(lt&rt)/len(lt|rt),
            'sign_agreement':sum((l[k]>=0)==(r[k]>=0) for k in common)/len(common) if common else None})
    return {'pairwise':comparisons,
        'mean_top5_jaccard':sum(c['top5_jaccard'] for c in comparisons)/len(comparisons),
        'min_local_r_squared':min(r['lime']['local_r_squared'] for r in runs),
        'max_local_r_squared':max(r['lime']['local_r_squared'] for r in runs),
        'max_absolute_surrogate_residual':max(abs(r['lime']['original_prediction_residual']) for r in runs)}


def main():
    items = prepare()
    print('Prepared 200 blinded annotation items across 12 aspects.',flush=True)
    import torch
    torch.set_num_threads(4)
    from src.explainability import TransformerExplainer, LABELS
    absa = TransformerExplainer('absa')
    provenance=json.loads((ROOT/'reports/kaggle-original/latest_model_recovery.json').read_text())
    hashes={r['path']:r['sha256'] for r in provenance['files']}
    digest=absa.weights_sha256()
    assert digest==hashes[absa.model_dir.relative_to(ROOT).as_posix()+'/model.safetensors']
    token_rows=[{'id':r['id'],'tokens':len(absa.tokenizer(r['sentence'],r['aspect'],truncation=False)['input_ids']),
                 'limit':128} for r in items]
    token_budget={'pairs':token_rows,'over_limit':sum(r['tokens']>128 for r in token_rows),
                  'max_tokens':max(r['tokens'] for r in token_rows)}
    assert token_budget['over_limit']==0,'Select shorter pilot sentences to avoid truncation'
    save('annotation_token_budget.json',token_budget)
    predictions=[]
    for aspect in ASPECT_LEXICON:
        group=[r for r in items if r['aspect']==aspect]
        for r,p in zip(group,absa.predict_proba([r['sentence'] for r in group],aspect=aspect)):
            predictions.append({'id':r['id'],'aspect':aspect,'prediction':LABELS[int(p.argmax())],
                                'probabilities':dict(zip(LABELS,map(float,p)))})
    save('annotation_predictions_PRIVATE.json', {'weights_sha256':digest,'predictions':predictions,
        'instruction':'Keep this separate from the blinded form until human labels are finished.'})
    diagnostics=[]
    cases=[('The case fits perfectly.','case','positive','isolated praise'),
           ('The charger does not work.','charging','negative','isolated complaint'),
           ('The case fits perfectly, but the charger does not work.','case','positive','mixed sentence'),
           ('The case fits perfectly, but the charger does not work.','charging','negative','mixed sentence'),
           ('The charger does not work, but the case fits perfectly.','case','positive','reversed clauses'),
           ('The charger does not work, but the case fits perfectly.','charging','negative','reversed clauses'),
           ('The case fits perfectly and the charger works well.','case','positive','both positive'),
           ('The case fits perfectly and the charger works well.','charging','positive','both positive'),
           ('The case fits badly and the charger does not work.','case','negative','both negative'),
           ('The case fits badly and the charger does not work.','charging','negative','both negative'),
           ('The battery lasts all day, but the screen is cracked.','battery','positive','second feature pair'),
           ('The battery lasts all day, but the screen is cracked.','screen','negative','second feature pair'),
           ('The battery lasts all day.','battery','positive','isolated battery'),
           ('The screen is cracked.','screen','negative','isolated screen')]
    for text,aspect,expected,kind in cases:
        p=absa.predict_proba([text],aspect=aspect)[0]
        diagnostics.append({'text':text,'aspect':aspect,'authored_expectation':expected,'kind':kind,
            'prediction':LABELS[int(p.argmax())],'probabilities':dict(zip(LABELS,map(float,p)))})
    save('mixed_aspect_diagnostics.json',{'examples':diagnostics,'weights_sha256':digest,
        'scope':'Authored behavioural probes, not a representative accuracy benchmark. Expectations are explicit linguistic judgements.',
        'production_model_changed':False})
    print('Finished model predictions and 14 mixed-aspect probes.',flush=True)
    # Two synthetic cases and six real short Amazon sentences, one per feature.
    examples=[{'text':cases[2][0],'aspect':'case','origin':'authored probe'},
              {'text':cases[3][0],'aspect':'charging','origin':'authored probe'}]
    for aspect in ['battery','screen','price','fit','quality','shipping']:
        r=next(r for r in items if r['aspect']==aspect and len(r['sentence'].split())<=30)
        examples.append({'text':r['sentence'],'aspect':aspect,'origin':'unlabelled Amazon pilot','id':r['id']})
    results=[]
    for i,example in enumerate(examples):
        print(f'Explanation stability {i+1}/{len(examples)} ({example["aspect"]})',flush=True)
        runs=[absa.explain(example['text'],aspect=example['aspect'],method='lime',seed=seed,lime_samples=512)
              for seed in [7,21,42,84,123]]
        shap=absa.explain(example['text'],aspect=example['aspect'],method='shap',max_evals=128)
        record={**example,'prediction':runs[0]['predicted_class'],'runs':runs,'shap':shap,
                'stability':stability(runs)}
        results.append(record)
        save(f'stability-example-{i+1}.json',record)
    save('stability_results.json',{'weights_sha256':digest,'strict_restore':absa.restore_audit,
        'examples':results,'seeds':[7,21,42,84,123], 'lime_samples':512,'shap_max_evals':128,
        'scope':'Eight local ABSA explanations; stability does not establish correctness or model-wide reliability.'})
    print('Completed all extended validation experiments.',flush=True)


if __name__=='__main__': main()
