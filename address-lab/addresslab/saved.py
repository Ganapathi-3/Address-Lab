"""Optional adapter for a trusted local scikit-learn pipeline."""
import csv
from pathlib import Path
import re
import sys

import joblib
import numpy as np

from .model import VERSION, REVIEW_THRESHOLD, prediction
from .synthetic import LABELS


def read_report(path: Path):
    """Read aggregate counts from an earlier run without using the training CSV."""
    report = {
        "version": VERSION, "data": "local", "labels": list(LABELS),
        "review_threshold": REVIEW_THRESHOLD, "confusion_matrix": None,
    }
    if not path.is_file():
        return report

    with path.open(encoding="utf-8-sig", newline="") as file:
        header, *rows = list(csv.reader(file))
    if tuple(header[1:]) != LABELS or tuple(r[0] for r in rows) != LABELS:
        raise ValueError("Unexpected class order in the local confusion matrix.")
    matrix = np.asarray([row[1:] for row in rows], dtype=int)
    if matrix.shape != (len(LABELS), len(LABELS)) or matrix.min() < 0 or not matrix.sum():
        raise ValueError("The local confusion matrix needs nonnegative counts for all five classes.")
    # For each class, actual support + predicted support = 2TP + FN + FP.
    denom = matrix.sum(axis=0) + matrix.sum(axis=1)
    f1 = 2 * matrix.diagonal() / np.maximum(denom, 1)
    return {
        **report, "confusion_matrix": matrix.tolist(), "test_rows": int(matrix.sum()),
        "accuracy": float(matrix.trace() / matrix.sum()), "macro_f1": float(f1.mean()),
    }


class SavedModel:
    def __init__(self, folder):
        root = Path(folder).resolve()
        # The serialised pipeline may refer to Python functions in the original project.
        # Both the model and its code must be trusted. No path comes from the web UI.
        sys.path.insert(0, str(root))
        try:
            self.pipeline = joblib.load(root / "best_model" / "classifier.joblib")
        finally:
            sys.path.pop(0)
        if not hasattr(self.pipeline, "predict_proba") or set(self.pipeline.classes_) != set(LABELS):
            raise ValueError("Expected predict_proba and the five property labels.")
        self.metrics = read_report(root / "reports" / "confusion_matrix.csv")

    def _signals(self, text, scores):
        # A saved pipeline may have no word coefficients. Omit one word at a time
        # and measure how much the original winner loses against the runner-up.
        words = list(re.finditer(r"[^\W\d_]{3,}", text))[:20]
        if not words:
            return []
        variants = [text[:m.start()] + " " + text[m.end():] for m in words]
        changed = self.pipeline.predict_proba(variants)
        first, second = (-scores).argsort(kind="stable")[:2]
        drops = (scores[first] - scores[second]) - (changed[:, first] - changed[:, second])
        ranked = [words[i].group().casefold() for i in (-drops).argsort() if drops[i] > 0.02]
        return list(dict.fromkeys(ranked))[:3]

    def classify(self, addresses, *, explain=False):
        scores = self.pipeline.predict_proba(addresses)
        rows = []
        for text, values in zip(addresses, scores, strict=True):
            row = prediction(self.pipeline.classes_, values, explain=explain)
            if explain:
                row["signals"] = self._signals(text, values)
            rows.append(row)
        return rows
