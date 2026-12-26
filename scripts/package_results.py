"""Prepare a browsable snapshot and ZIP of the verified, corrected results."""
from pathlib import Path
import csv
import hashlib
import html
import json
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
OUT.mkdir(parents=True, exist_ok=True)
FILES = {
 'sentiment_comparison.csv': 'reports/kaggle-original/notebook-2-v3/model_comparison.csv',
 'aspect_model_comparison.csv': 'reports/kaggle-original/notebook-3-v3/absa_model_comparison.csv',
 'project_report.md': 'reports/FINAL_PROJECT_REPORT.md',
 'literature_comparison.md': 'reports/LITERATURE_COMPARISON.md',
 'explainability_results.md': 'reports/EXPLAINABILITY_RESULTS.md',
 'sentiment_checkpoint_audits.json': 'reports/kaggle-original/notebook-2-v3/checkpoint_restore_audits.json',
 'aspect_checkpoint_audits.json': 'reports/kaggle-original/notebook-3-v3/checkpoint_restore_audits.json',
 'sentiment_validation.json': 'reports/notebook2_v3_validation.json',
 'aspect_validation.json': 'reports/notebook3_validation.json',
 'product_validation.json': 'reports/notebook4_v2_validation.json',
}
for name in ['product_verdicts_test.csv','product_aspect_summary_test.csv','input_provenance.json',
             'sentiment_test_metrics.json','error_analysis_corrected.json',
             'error_analysis_predictions.csv','negation_examples.csv']:
    FILES[name] = 'reports/kaggle-original/notebook-4-v2/'+name
csv_dir = OUT/'results'
csv_dir.mkdir(exist_ok=True)
for name, source in FILES.items():
    shutil.copy2(ROOT/source, csv_dir/name)
def read_csv(name):
    with (csv_dir/name).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))
sentiment = sorted([r for r in read_csv('sentiment_comparison.csv') if r['split']=='test'], key=lambda r: float(r['macro_f1']), reverse=True)
aspect = read_csv('aspect_model_comparison.csv')
products = read_csv('product_verdicts_test.csv')
counts = read_csv('product_aspect_summary_test.csv')
validation = json.loads((csv_dir/'product_validation.json').read_text())
error = json.loads((csv_dir/'error_analysis_corrected.json').read_text())
assert validation['validation_passed'] and validation['corrected_model_hashes_verified']
assert len(sentiment)==7 and len(aspect)==5 and len(products)==200 and len(counts)==1958
data = {'sentiment':sentiment, 'aspect':aspect, 'products':products, 'counts':counts,
        'validation':validation, 'error':error}
(OUT/'build/results.json').write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
def table(rows, fields):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(title)+'</th>' for _,title,_ in fields)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(fmt(row[key]))+'</td>' for key,_,fmt in fields)+'</tr>' for row in rows)+'</tbody></table>'
rate = lambda x: f'{float(x)*100:.2f}%'
f1 = lambda x: f'{float(x):.4f}'
comparison_fields = [('model','Model',str),('accuracy','Accuracy',rate),('macro_f1','Macro-F1',f1)]
st = table(sentiment,comparison_fields)
at = table(aspect,comparison_fields)
product_fields=[('title','Product',str),('parent_asin','Product ID',str),('verdict','Verdict',str),
                ('score','Score',lambda x:f'{float(x):+.3f}'),('mentions','Aspect mentions',str),
                ('mean_stars','Mean stars',lambda x:f'{float(x):.2f}'),('summary','Reasons',str)]
if (csv_dir/'product_summaries_with_aspect_ratings.csv').exists():
    derived={row['parent_asin']:row['estimated_aspect_ratings_summary'] for row in read_csv('product_summaries_with_aspect_ratings.csv')}
    for product in products:
        product['estimated_aspect_ratings_summary']=derived[product['parent_asin']]
    product_fields.append(('estimated_aspect_ratings_summary','Estimated aspect ratings',str))
pt=table(products,product_fields)
rating_section = ''
if (OUT/'build/aspect_ratings.json').exists():
    rating_data = json.loads((OUT/'build/aspect_ratings.json').read_text(encoding='utf-8'))
    options = ''.join(f'<option value="{html.escape(row["parent_asin"],quote=True)}">{html.escape(row["title"])} ({row["parent_asin"]})</option>' for row in products)
    rows = ''.join('<tr data-product="'+html.escape(row['parent_asin'],quote=True)+'"'+(' hidden' if row['parent_asin']!=products[0]['parent_asin'] else '')+'>'+''.join('<td>'+html.escape(str(value))+'</td>' for value in [row['aspect'].title(),f"{row['estimated_rating_out_of_5']:.2f}/5",row['mentions'],row['evidence_volume'],row['sentiment_balance']])+'</tr>' for row in rating_data['ratings'])
    rating_section = '<section><h2>Estimated rating for every aspect</h2><p>Negative mentions count as 1, neutral as 3 and positive as 5. Their average gives an estimated rating out of 5. These are sentiment-derived scores, not actual customer feature stars.</p><label for="ratedProduct">Choose a product:</label><br><select id="ratedProduct" style="max-width:100%;padding:12px;margin:12px 0">'+options+'</select><div class="scroll"><table id="ratings"><thead><tr><th>Aspect</th><th>Estimated rating</th><th>Mentions</th><th>Evidence volume</th><th>Sentiment balance</th></tr></thead><tbody>'+rows+'</tbody></table></div><p class="note">Evidence volume: High means 30+ mentions, Medium 10–29, Low 1–9. Mentions may come from the same review. An aspect with no mentions gets no rating.</p><a href="results/estimated_aspect_ratings.csv">Download all aspect ratings</a></section>'
document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ShopWiseAI results</title><style>
body{{font:16px/1.55 Arial,sans-serif;color:#172331;background:#f5f7fa;margin:0}}main{{max-width:1160px;margin:auto;padding:32px 24px}}
h1{{font-size:36px;margin:0}}h2{{font-size:24px;margin:0 0 12px}}.intro{{color:#526172}}section{{background:white;padding:24px;margin:22px 0;border:1px solid #dbe2eb;border-radius:12px}}
.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.card{{background:#eaf0f9;border-radius:10px;padding:18px}}.card strong{{font-size:30px;display:block;color:#254777}}
.comparisons{{display:grid;grid-template-columns:1fr 1fr;gap:20px}}table{{border-collapse:collapse;width:100%;font-size:14px}}th{{background:#223d65;color:white;text-align:left;padding:11px}}td{{padding:11px;border-bottom:1px solid #e5e9f0;vertical-align:top}}tr:nth-child(even){{background:#f7f9fc}}
.scroll{{overflow:auto}}.note{{color:#526172;font-size:14px}}a{{color:#174e9a}}input{{width:100%;max-width:600px;box-sizing:border-box;padding:12px;border:1px solid #b8c5d7;border-radius:6px;margin:0 0 14px}}
@media(max-width:760px){{.comparisons,.cards{{grid-template-columns:1fr}}main{{padding:20px 12px}}}}
</style><main><h1>ShopWiseAI results</h1><p class="intro">Corrected saved runs: sentiment notebook 2 v3, aspect notebook 3 v3, product notebook 4 v2. Packaged 13 October 2026.</p>
<div class="cards"><div class="card"><strong>60,000</strong>Test reviews</div><div class="card"><strong>200</strong>Products, 300 reviews each</div><div class="card"><strong>12</strong>Model comparisons across two tasks</div></div>
<section><h2>What was completed</h2><p>Recovered the data and trained models, checked product-separated review splits, compared seven sentiment models, corrected the sentence-separated aspect evaluation, fixed best-checkpoint restoration, and regenerated product results and error analysis with the corrected model.</p><p>All three sentiment transformers passed strict checkpoint restoration. The corrected refresh used the expected model hashes and reproduced DistilBERT's 86.36% accuracy and 0.7029 macro-F1.</p></section>
<div class="comparisons"><section><h2>Overall review sentiment</h2>{st}<p class="note">60,000 Amazon reviews. Labels come from star ratings. Macro-F1 gives each class equal weight. Classical and transformer training budgets differ.</p><a href="https://www.kaggle.com/code/pranavkumar2007/shop-wise-ai-2">Source: notebook 2 version 3</a></section>
<section><h2>Sentiment about individual features</h2>{at}<p class="note">354 SemEval laptop test examples. No sentences overlap with training or validation. These scores do not measure Amazon aspect accuracy.</p><a href="https://www.kaggle.com/code/pranavkumar2007/shopwise-ai-3">Source: notebook 3 version 3</a></section></div>
<section><h2>How to interpret the comparison</h2><p>RoBERTa leads both tasks. DistilBERT is smaller and its recorded GPU throughput is faster than the larger fine-tuned models. The product pipeline uses the saved DistilBERT models. Neutral sentiment remains difficult.</p></section>
<section><h2>Product verdicts</h2><div class="cards"><div class="card"><strong>52</strong>Recommended (26%)</div><div class="card"><strong>136</strong>Mixed (68%)</div><div class="card"><strong>12</strong>Avoid (6%)</div></div><p>78,968 aspect mentions across 1,958 product/feature rows. Verdict scores correlate with average product stars at Spearman 0.5651.</p><p class="note">Feature matching uses keywords. Verdict thresholds are fixed rules. Verdicts summarize review evidence and have not been tested against human buying recommendations.</p></section>
<section><h2>Error analysis</h2><p>On the fixed 10,000-review sample: both models correct {error['both_correct']:,}; only DistilBERT correct {error['only_distilbert']:,}; only logistic regression correct {error['only_baseline']:,}; both wrong {error['both_wrong']:,}.</p><p>For {error['negation_reviews']:,} reviews containing “not” or “n't”, DistilBERT accuracy is {rate(error['distilbert_acc_with_negation'])} versus {rate(error['baseline_acc_with_negation'])} for logistic regression. This is an observational slice, not a causal experiment.</p></section>
<section><h2>Browse all 200 products</h2><input id="search" placeholder="Search by product, ID, verdict or reason" aria-label="Search products"><div class="scroll" id="products">{pt}</div></section>
{rating_section}
<section><h2>Files</h2><p><a href="ShopWiseAI-results.xlsx">Excel workbook</a> · <a href="results/project_report.md">Detailed report</a> · <a href="results/product_verdicts_test.csv">Product CSV</a></p><p class="note">The ZIP contains this viewer, the Excel workbook, corrected CSV/JSON outputs and validation records. Trained-model binaries and the large raw review splits remain in the project folder.</p></section>
</main><script>document.getElementById('search').addEventListener('input',e=>{{let q=e.target.value.toLowerCase();document.querySelectorAll('#products tbody tr').forEach(r=>r.hidden=!r.textContent.toLowerCase().includes(q))}});const picker=document.getElementById('ratedProduct');if(picker)picker.addEventListener('change',e=>{{document.querySelectorAll('#ratings tbody tr').forEach(r=>r.hidden=r.dataset.product!==e.target.value)}});</script></html>'''
(OUT/'ShopWiseAI-results.html').write_text(document, encoding='utf-8')
if '--zip' in sys.argv:
    notebook_dir = OUT/'notebooks'
    notebook_manifest = json.loads((notebook_dir/'notebook_manifest.json').read_text())
    assert len(notebook_manifest['files'])==4 and not notebook_manifest['errors']
    assert all(record['output_blocks']>0 and record['error_outputs']==0 for record in notebook_manifest['files'])
    for record in notebook_manifest['files']:
        assert hashlib.sha256((notebook_dir/record['file']).read_bytes()).hexdigest()==record['sha256']
    explanation_source = ROOT/'reports/explainability'
    explanation_target = OUT/'explainability'
    if (explanation_source/'validation.json').exists():
        assert json.loads((explanation_source/'validation.json').read_text())['checks_passed']
        explanation_target.mkdir(exist_ok=True)
        for file in explanation_source.iterdir():
            if file.is_file() and file.suffix in ['.json','.html','.csv','.png']:
                shutil.copy2(file,explanation_target/file.name)
        explanation_code=explanation_target/'source'
        explanation_code.mkdir(exist_ok=True)
        for name,source in [('explainability.py','src/explainability.py'),
                            ('checkpoints.py','src/checkpoints.py'),
                            ('explain_reviews.py','scripts/explain_reviews.py'),
                            ('requirements-explainability.txt','requirements-explainability.txt')]:
            shutil.copy2(ROOT/source,explanation_code/name)
    extended_target = OUT/'extended-validation'
    if (ROOT/'reports/extended-validation/validation.json').exists():
        assert json.loads((ROOT/'reports/extended-validation/validation.json').read_text())['checks_passed']
        extended_target.mkdir(exist_ok=True)
        for file in (ROOT/'reports/extended-validation').iterdir():
            if file.is_file(): shutil.copy2(file,extended_target/file.name)
        (extended_target/'source').mkdir(exist_ok=True)
        for name in ['extend_validation.py','evaluate_human_aspects.py','report_extended_validation.py','plot_extended_validation.py']:
            shutil.copy2(ROOT/'scripts'/name,extended_target/'source'/name)
    guide = OUT/'START_HERE.md'
    guide.write_text('''# ShopWiseAI: teacher review package

There are four presentation notebooks with saved outputs. Notebooks 1–3 are
original executed Kaggle downloads. Notebook 4 merges executed product results
with former notebooks 5 and 6 (local explanation and diagnostic evidence).
Original section cells and outputs are preserved; this is not a newly executed
single-kernel run. You do not need to rerun training to view the results.
Open the .ipynb files in VS Code with its Jupyter support, JupyterLab, or a
notebook viewer. Start with ShopWiseAI-results.html for the readable summary.

| File in notebooks/ | What it demonstrates | Cells with saved outputs | Plots |
|---|---|---:|---:|
| ShopWiseAI-1-v1-executed.ipynb | Data preparation, EDA, product-separated splits | 23 | 5 |
| ShopWiseAI-2-v3-executed.ipynb | Seven sentiment models and fixed checkpoint audits | 19 | 15 |
| ShopWiseAI-3-v3-executed.ipynb | Five ABSA models and sentence-separated test evaluation | 17 | 6 |
| ShopWiseAI-4-Results-and-explainability-executed.ipynb | Product results, error analysis, SHAP/LIME and diagnostics | 16 | 8 |

The merged notebook's Part A contains the executed Kaggle notebook 4 v2
results. Part B loads real SHAP/LIME results, verifies reconstruction and
displays four explanation figures. Part C reviews mixed-feature probes and
five-seed stability with two further figures. The explainability/ and
extended-validation/ folders contain the full evidence. These local sections
are not a new accuracy benchmark or causal proof.

For final sentiment error analysis, use notebook 4 version 2. Notebook 3's
ABSA comparison remains valid, but its original sentiment error-analysis
section used the earlier sentiment model. Notebook 4 refreshes that analysis
with corrected notebook 2 version 3 weights. All source-section cells and
outputs are preserved unaltered in the merged notebook.

The results/ folder contains the full comparison CSVs, all 200 product
summaries, 1,958 aspect-count rows, 10,000-review error-analysis predictions,
checkpoint audits, validation records and the consolidated report.
ShopWiseAI-results.xlsx provides the main tables in Excel.

The model/evaluation pipeline and corrected results are complete. The final
presentation and formal submission formatting remain open. App development
is excluded from this project. Product verdicts are rule-based summaries and have not been
validated as human buying recommendations. Amazon aspect accuracy is unmeasured.

The package excludes large trained-model binaries and raw review splits;
those are preserved in the project folder. notebook_manifest.json and
results_manifest.json record file hashes and saved-run provenance.
''', encoding='utf-8')
    if (extended_target/'validation.json').exists():
        with guide.open('a',encoding='utf-8') as handle:
            handle.write('\nPart C of merged notebook 4 displays 14 authored mixed-feature probes and eight five-seed LIME/SHAP experiments. Open extended-validation/Extended-validation.html for findings, and Label-Amazon-aspects.html to independently label 200 real pairs. Human Amazon accuracy remains pending your labels. Do not consult annotation_predictions_PRIVATE.json before labelling.\n')
    deliverables = [OUT/'ShopWiseAI-results.html',OUT/'ShopWiseAI-results.xlsx',guide]+list(csv_dir.iterdir())+list(notebook_dir.iterdir())
    if extended_target.exists(): deliverables += [file for file in extended_target.rglob('*') if file.is_file()]
    if explanation_target.exists(): deliverables += [file for file in explanation_target.rglob('*') if file.is_file()]
    architecture_prefix = 'ShopWiseAI-architecture-professional-XAI' if (OUT/'ShopWiseAI-architecture-professional-XAI.png').exists() else ('ShopWiseAI-architecture-professional' if (OUT/'ShopWiseAI-architecture-professional.png').exists() else 'ShopWiseAI-architecture')
    deliverables += [OUT/f'{architecture_prefix}.{extension}' for extension in ['png','svg'] if (OUT/f'{architecture_prefix}.{extension}').is_file()]
    assert all(path.is_file() for path in deliverables)
    manifests = [{'file':str(path.relative_to(OUT)).replace('\\','/'), 'bytes':path.stat().st_size,
                  'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in deliverables]
    manifest_path = OUT/'results_manifest.json'
    manifest_path.write_text(json.dumps(manifests, indent=2), encoding='utf-8')
    bundle = OUT/'ShopWiseAI-results.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in deliverables+[manifest_path]:
            archive.write(path, path.relative_to(OUT))
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
    notebooks_zip = OUT/'ShopWiseAI-executed-notebooks.zip'
    with zipfile.ZipFile(notebooks_zip, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in list(notebook_dir.iterdir())+[guide]+([file for file in explanation_target.rglob('*') if file.is_file()] if explanation_target.exists() else [])+([file for file in extended_target.rglob('*') if file.is_file()] if extended_target.exists() else []):
            archive.write(path, path.relative_to(OUT))
    with zipfile.ZipFile(notebooks_zip) as archive:
        assert archive.testzip() is None
    print(f'Package verified: {bundle.name}, {bundle.stat().st_size:,} bytes, {len(deliverables)+1} files.')
else:
    print('Prepared viewer and workbook data from verified saved results.')
