import unittest
import pandas as pd
from src.data_validation import validate_review_splits


class ReviewSplitTests(unittest.TestCase):
    def setUp(self):
        self.splits = {name: pd.DataFrame({"parent_asin": [f"{name}-{i}" for i in range(3)],
                         "bert_text": ["bad", "okay", "great"], "classical_text": ["bad", "okay", "great"],
                         "rating": [1, 3, 5]}) for name in ("train", "val", "test")}

    def test_disjoint_splits_report_counts(self):
        result = validate_review_splits(self.splits)
        self.assertEqual(result["test"]["reviews"], 3)
        self.assertEqual(result["train"]["sentiment_counts"]["neutral"], 1)

    def test_product_overlap_blocks_training(self):
        self.splits["test"].loc[0, "parent_asin"] = "train-0"
        with self.assertRaisesRegex(ValueError, "Product leakage"):
            validate_review_splits(self.splits)

    def test_invalid_rating_blocks_training(self):
        self.splits["val"].loc[0, "rating"] = 6
        with self.assertRaisesRegex(ValueError, "ratings"):
            validate_review_splits(self.splits)


if __name__ == "__main__":
    unittest.main()
