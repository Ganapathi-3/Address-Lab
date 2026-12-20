"""A small in-memory classifier for the reproducible demo."""
import json
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import FeatureUnion
from threadpoolctl import threadpool_limits

from .synthetic import LABELS, generate

VERSION = "1.0"
REVIEW_THRESHOLD = 0.65
ZERO_WIDTH = re.compile(r"[\u200b-\u200f\ufeff\u2060\u00ad]")
NUMBER = re.compile(r"\d+")
NON_WORD = re.compile(r"[\W_]+")
# Fold common lookalikes when an address contains Latin letters, as in “Flаt”.
LOOKALIKES = str.maketrans({"а": "a", "е": "e", "о": "o", "с": "c", "і": "i", "р": "p"})


def normalize(address: str) -> str:
    text = unicodedata.normalize("NFKC", address).casefold()
    text = ZERO_WIDTH.sub("", text)
    if re.search("[a-z]", text):
        text = text.translate(LOOKALIKES)
    text = NUMBER.sub(" 0 ", text)
    return NON_WORD.sub(" ", text).strip()


def prediction(classes, scores, *, explain):
    best = scores.argmax()
    result = {
        "categories": str(classes[best]),
        "confidence": float(scores[best]),
        "needs_review": bool(scores[best] < REVIEW_THRESHOLD),
    }
    if explain:
        result["probabilities"] = dict(zip(classes, scores.tolist(), strict=True))
    return result


class AddressModel:
    def __init__(self):
        self.features = FeatureUnion([
            ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=3)),
            ("characters", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=4)),
        ])
        self.classifier = LogisticRegression(C=2.0, max_iter=300)
        train, test = generate("train"), generate("test")
        train_x, train_y = zip(*train)
        test_x, test_y = zip(*test)
        with threadpool_limits(limits=1):
            train_matrix = self.features.fit_transform([normalize(x) for x in train_x])
            self.classifier.fit(train_matrix, train_y)
        self.terms = self.features.transformer_list[0][1].get_feature_names_out()
        scores = self.classifier.predict_proba(self.features.transform([normalize(x) for x in test_x]))
        predicted = self.classifier.classes_[scores.argmax(axis=1)]
        flagged = scores.max(axis=1) < REVIEW_THRESHOLD
        errors = predicted != test_y
        self.metrics = {
            "version": VERSION, "data": "synthetic", "labels": list(LABELS),
            "train_rows": len(train), "test_rows": len(test),
            "accuracy": round(accuracy_score(test_y, predicted), 5),
            "macro_f1": round(f1_score(test_y, predicted, average="macro"), 5),
            "confusion_matrix": confusion_matrix(test_y, predicted, labels=LABELS).tolist(),
            "review_threshold": REVIEW_THRESHOLD,
            "flagged_rows": int(flagged.sum()), "errors": int(errors.sum()),
            "flagged_errors": int((errors & flagged).sum()),
        }

    def _signals(self, row, first, second):
        """Positive word contributions to the winning margin versus the next class."""
        weights = self.classifier.coef_[first] - self.classifier.coef_[second]
        terms = []
        for index, value in zip(row.indices, row.data):
            if index < len(self.terms) and weights[index] * value > 0.05:
                term = str(self.terms[index])
                if " " not in term and term != "no":
                    terms.append((weights[index] * value, term))
        return [term for _, term in sorted(terms, reverse=True)[:3]]

    def classify(self, addresses: list[str], *, explain=False):
        matrix = self.features.transform([normalize(x) for x in addresses])
        scores = self.classifier.predict_proba(matrix)
        results = []
        for i, row in enumerate(scores):
            item = prediction(self.classifier.classes_, row, explain=explain)
            if explain:
                best, second = (-row).argsort(kind="stable")[:2]
                item["signals"] = self._signals(matrix[i], best, second)
            results.append(item)
        return results


if __name__ == "__main__":
    print(json.dumps(AddressModel().metrics, indent=2))
