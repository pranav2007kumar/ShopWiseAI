"""Guard against class mismatch and explanations with changing aspect context."""
import unittest
from src.explainability import TransformerExplainer, normalized_labels


class FakeTokenizer:
    def __call__(self, text, pair, truncation=False):
        return {'input_ids':list(range(len(text.split())+len((pair or '').split())+3))}


class ExplainabilityTests(unittest.TestCase):
    def engine(self, task='sentiment'):
        engine=TransformerExplainer.__new__(TransformerExplainer)
        engine.task=task
        engine.max_length=12
        engine.tokenizer=FakeTokenizer()
        return engine

    def test_reorders_real_label_names(self):
        self.assertEqual(normalized_labels({0:'positive',1:'negative',2:'neutral'}),[1,2,0])

    def test_rejects_duplicate_labels(self):
        with self.assertRaises(ValueError):
            normalized_labels({0:'positive',1:'positive',2:'neutral'})

    def test_rejects_extra_class(self):
        with self.assertRaises(ValueError):
            normalized_labels({0:'negative',1:'neutral',2:'positive',3:'mixed'})

    def test_requires_aspect_for_absa(self):
        with self.assertRaises(ValueError):
            self.engine('absa').validate_input('The case fits well')
        self.engine('absa').validate_input('The case fits well','case')

    def test_refuses_silent_explanation_truncation(self):
        with self.assertRaisesRegex(ValueError,'shorter sentence'):
            self.engine().validate_input('word '*13)

    def test_rejects_empty_text_and_unexpected_aspect(self):
        with self.assertRaises(ValueError): self.engine().validate_input(' ')
        with self.assertRaises(ValueError): self.engine().validate_input('Good case','case')


if __name__=='__main__': unittest.main()
