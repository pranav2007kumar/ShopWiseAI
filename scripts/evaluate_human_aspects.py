"""Evaluate independently completed labels; never auto-fill human gold labels."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/extended-validation'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('labels',type=Path)
    args=parser.parse_args()
    submitted=json.loads(args.labels.read_text(encoding='utf-8'))
    if submitted.get('schema')!='shopwise-human-labels-v1': raise ValueError('Wrong label format')
    items=json.loads((OUT/'annotation_items.json').read_text(encoding='utf-8'))
    predictions=json.loads((OUT/'annotation_predictions_PRIVATE.json').read_text())['predictions']
    known={r['id']:r for r in items};preds={r['id']:r for r in predictions}
    allowed={'positive','negative','neutral','mixed','not_applicable','unclear',''}
    gold=[];guess=[];excluded={};per_aspect={}
    for identifier,entry in submitted['labels'].items():
        if identifier not in known or entry['label'] not in allowed: raise ValueError('Invalid ID or label')
        label=entry['label']
        if label not in {'positive','negative','neutral'}:
            excluded[label or 'unlabelled']=excluded.get(label or 'unlabelled',0)+1;continue
        gold.append(label);guess.append(preds[identifier]['prediction'])
        aspect=known[identifier]['aspect'];stats=per_aspect.setdefault(aspect,{'n':0,'correct':0})
        stats['n']+=1;stats['correct']+=int(guess[-1]==label)
    if not gold: raise ValueError('No usable human labels. Finish labelling first.')
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix
    classes=['negative','neutral','positive']
    for stats in per_aspect.values(): stats['accuracy']=stats['correct']/stats['n']
    result={'usable_labelled_pairs':len(gold),'total_items':len(items),
        'missing_entries':len(known.keys()-submitted['labels'].keys()),'excluded':excluded,
        'accuracy':accuracy_score(gold,guess),
        'macro_f1':f1_score(gold,guess,labels=classes,average='macro',zero_division=0),
        'class_order':classes,'confusion_matrix':confusion_matrix(gold,guess,labels=classes).tolist(),
        'per_aspect':per_aspect,'scope':'Stratified short-sentence Amazon pilot; mixed, unclear and not-applicable excluded from three-class scoring. Single-annotator labels unless independently adjudicated.'}
    (OUT/'human_evaluation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
