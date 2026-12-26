"""Add transparent 1–5 sentiment-derived ratings to verified aspect counts."""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
SOURCE = ROOT/'data/processed/notebook-4-v2'
with (SOURCE/'product_verdicts_test.csv').open(newline='',encoding='utf-8') as stream:
    products = list(csv.DictReader(stream))
titles = {row['parent_asin']: row['title'] for row in products}
with (SOURCE/'product_aspect_summary_test.csv').open(newline='',encoding='utf-8') as stream:
    counts = list(csv.DictReader(stream))
ratings = []
for row in counts:
    neg, neu, pos, n = [int(row[key]) for key in ['negative','neutral','positive','mentions']]
    assert n == neg + neu + pos and n > 0
    value = (neg + 3*neu + 5*pos)/n
    assert 1 <= value <= 5
    ratings.append({'parent_asin': row['parent_asin'], 'title': titles[row['parent_asin']],
        'aspect': row['aspect'], 'estimated_rating_out_of_5': round(value,2),
        'negative': neg, 'neutral': neu, 'positive': pos, 'mentions': n,
        'evidence_volume': 'High' if n >= 30 else ('Medium' if n >= 10 else 'Low'),
        'sentiment_balance': 'Positive leaning' if pos > neg else ('Negative leaning' if neg > pos else 'Balanced')})
target = OUT/'results'
target.mkdir(exist_ok=True)
def write(name, rows, fields):
    with (target/name).open('w',newline='',encoding='utf-8-sig') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
write('estimated_aspect_ratings.csv', ratings, list(ratings[0]))
aspects = sorted({row['aspect'] for row in ratings})
by_product = {}
for row in ratings:
    by_product.setdefault(row['parent_asin'],[]).append(row)
wide, summaries = [], []
for product in products:
    details = by_product.get(product['parent_asin'],[])
    lookup = {row['aspect']: row for row in details}
    wide.append({'parent_asin':product['parent_asin'],'title':product['title'],
                 **{aspect:lookup[aspect]['estimated_rating_out_of_5'] if aspect in lookup else 'n.a.' for aspect in aspects}})
    summary = '; '.join(f"{row['aspect'].title()}: {row['estimated_rating_out_of_5']:.2f}/5 ({row['mentions']} mentions, {row['evidence_volume'].lower()} evidence volume)"
                        for row in sorted(details,key=lambda row:row['mentions'],reverse=True))
    summaries.append({'parent_asin':product['parent_asin'],'title':product['title'],
                     'verdict':product['verdict'],'estimated_aspect_ratings_summary':summary})
write('product_aspect_ratings.csv',wide,['parent_asin','title']+aspects)
write('product_summaries_with_aspect_ratings.csv',summaries,list(summaries[0]))
note = {'rating_type':'Estimated sentiment-derived aspect rating; not customer feature stars',
        'formula':'(negative_count + 3*neutral_count + 5*positive_count) / mentions',
        'mapping':{'negative':1,'neutral':3,'positive':5},
        'rows':len(ratings),'products':len(products),'aspects':aspects,
        'no_mentions':'n.a.; no rating is assigned',
        'evidence_volume':{'High':'30+ mentions','Medium':'10–29 mentions','Low':'1–9 mentions'},
        'limitations':['Illustrative linear scale, not calibrated customer stars.',
                       'Counts are model predictions on keyword-matched sentence/aspect pairs.',
                       'Multiple mentions can come from the same review; mention count is not unique reviewers.',
                       'Amazon aspect accuracy is unmeasured.']}
(target/'aspect_rating_method.json').write_text(json.dumps(note,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
(OUT/'build/aspect_ratings.json').write_text(json.dumps({'ratings':ratings,'wide':wide,'method':note},ensure_ascii=False),encoding='utf-8')
print(f'Created estimated ratings for {len(ratings)} product/aspect pairs across {len(products)} products.')
print(json.dumps([r for r in ratings if r['parent_asin']=='B002JTWRN8' and r['aspect'] in ['quality','fit','price','case','battery']],indent=2))
