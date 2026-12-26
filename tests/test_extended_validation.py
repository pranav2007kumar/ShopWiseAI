import unittest
import contextlib, io, json, tempfile
from pathlib import Path
from unittest.mock import patch
from scripts.extend_validation import stability
from scripts import evaluate_human_aspects

class StabilityChecks(unittest.TestCase):
    def records(self,features):
        return [{'lime':{'seed':i,'features':[{'index':k,'weight':w} for k,w in enumerate(values)],
                 'local_r_squared':.8,'original_prediction_residual':.02}} for i,values in enumerate(features)]
    def test_same_top_features_with_changed_weights(self):
        result=stability(self.records([[1,2,3,4,5,0],[2,3,4,5,6,0]]))
        self.assertEqual(result['mean_top5_jaccard'],1)
    def test_different_sets_and_signs(self):
        result=stability(self.records([[1,2,3,4,5,0],[0,-2,-3,-4,-5,6]]))
        self.assertAlmostEqual(result['mean_top5_jaccard'],4/6)
        self.assertLess(result['pairwise'][0]['sign_agreement'],1)

class HumanLabelChecks(unittest.TestCase):
    def reject(self,labels,message):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            (folder/'annotation_items.json').write_text(json.dumps([{'id':'A001','aspect':'case'}]))
            (folder/'annotation_predictions_PRIVATE.json').write_text(json.dumps({'predictions':[{'id':'A001','prediction':'positive'}]}))
            submitted=folder/'labels.json'
            submitted.write_text(json.dumps({'schema':'shopwise-human-labels-v1','labels':labels}))
            with patch.object(evaluate_human_aspects,'OUT',folder),patch('sys.argv',['evaluate',str(submitted)]):
                with self.assertRaisesRegex(ValueError,message):evaluate_human_aspects.main()
            self.assertFalse((folder/'human_evaluation.json').exists())
    def test_unlabelled_items_do_not_become_gold(self):
        self.reject({'A001':{'label':''}},'No usable human labels')
    def test_unknown_identifier_is_rejected(self):
        self.reject({'A999':{'label':'positive'}},'Invalid ID')

if __name__=='__main__':unittest.main()
