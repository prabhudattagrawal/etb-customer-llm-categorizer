import unittest

import pandas as pd

from evaluation.plots import normalized_confusion


class NormalizedConfusionTests(unittest.TestCase):
    def test_rows_are_normalized_and_ordered_by_taxonomy(self):
        predictions = pd.DataFrame({
            "category": ["B", "B", "A", "A", "A"],
            "pred": ["B", "A", "A", "A", "B"],
        })

        matrix = normalized_confusion(predictions, "pred", labels=["A", "B"])

        self.assertEqual(list(matrix.index), ["A", "B"])
        self.assertEqual(list(matrix.columns), ["A", "B"])
        self.assertAlmostEqual(matrix.loc["A", "A"], 2 / 3)
        self.assertAlmostEqual(matrix.loc["A", "B"], 1 / 3)
        self.assertAlmostEqual(matrix.loc["B", "A"], 0.5)
        self.assertAlmostEqual(matrix.loc["B", "B"], 0.5)
        self.assertAlmostEqual(matrix.sum(axis=1).max(), 1.0)

    def test_unseen_taxonomy_labels_are_dropped(self):
        predictions = pd.DataFrame({"category": ["A"], "pred": ["A"]})

        matrix = normalized_confusion(predictions, "pred", labels=["A", "Z"])

        self.assertEqual(list(matrix.index), ["A"])

    def test_unexpected_labels_are_appended_sorted(self):
        predictions = pd.DataFrame({
            "category": ["A", "A"],
            "pred": ["A", "INVALID"],
        })

        matrix = normalized_confusion(predictions, "pred", labels=["A"])

        self.assertEqual(list(matrix.index), ["A", "INVALID"])
        self.assertAlmostEqual(matrix.loc["A", "INVALID"], 0.5)

    def test_missing_columns_raise(self):
        with self.assertRaises(ValueError):
            normalized_confusion(pd.DataFrame({"category": ["A"]}), "pred")

    def test_empty_predictions_raise(self):
        predictions = pd.DataFrame({"category": [], "pred": []})
        with self.assertRaises(ValueError):
            normalized_confusion(predictions, "pred")


if __name__ == "__main__":
    unittest.main()
