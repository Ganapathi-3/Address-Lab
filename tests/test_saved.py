import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from addresslab.saved import SavedModel, read_report
from addresslab.synthetic import LABELS


class LocalPipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))

    def test_saved_pipeline_works_without_training_data_or_report(self):
        model = make_pipeline(TfidfVectorizer(), LogisticRegression())
        examples = ["flat", "house", "farm", "shop", "road"]
        model.fit(examples * 5, list(LABELS) * 5)
        folder = self.root / "best_model"
        folder.mkdir()
        joblib.dump(model, folder / "classifier.joblib")

        local = SavedModel(self.root)
        self.assertEqual(local.metrics["data"], "local")
        self.assertIsNone(local.metrics["confusion_matrix"])
        rows = local.classify(examples, explain=True)
        self.assertEqual([row["categories"] for row in rows], list(LABELS))
        self.assertEqual(rows[3]["signals"], ["shop"])
        for row, expected in zip(rows, model.predict_proba(examples), strict=True):
            self.assertAlmostEqual(row["confidence"], max(expected))

    def test_scores_come_from_aggregate_counts(self):
        path = self.root / "matrix.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["actual", *LABELS])
            for i, name in enumerate(LABELS):
                row = [0] * len(LABELS)
                row[i] = 3
                row[(i + 1) % len(LABELS)] = 1
                writer.writerow([name, *row])
        metrics = read_report(path)
        self.assertEqual(metrics["test_rows"], 20)
        self.assertAlmostEqual(metrics["accuracy"], 0.75)
        self.assertAlmostEqual(metrics["macro_f1"], 0.75)

    def test_mismatched_report_cannot_be_presented_as_a_valid_score(self):
        path = self.root / "wrong.csv"
        path.write_text("actual,flat,house\nflat,1,0\nhouse,0,1\n")
        with self.assertRaisesRegex(ValueError, "class order"):
            read_report(path)
