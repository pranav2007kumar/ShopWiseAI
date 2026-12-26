import unittest
import pandas as pd
from src.evaluation import split_absa_by_sentence


class GroupedSplitTests(unittest.TestCase):
    def test_aspects_of_same_sentence_stay_together(self):
        frame = pd.DataFrame([
            {"text": f"Sentence {i}", "span": span, "label": label}
            for i in range(100)
            for span, label in zip(("battery", "screen", "price"), ("positive", "negative", "neutral"))
        ])
        parts = split_absa_by_sentence(frame)
        self.assertEqual(sum(map(len, parts)), len(frame))
        sets = [set(part.text) for part in parts]
        for i in range(3):
            for j in range(i + 1, 3):
                self.assertFalse(sets[i] & sets[j])
        for first, second in zip(parts, split_absa_by_sentence(frame)):
            pd.testing.assert_frame_equal(first, second)


if __name__ == "__main__":
    unittest.main()
