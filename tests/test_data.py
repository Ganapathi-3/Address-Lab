import unittest
from collections import Counter

from addresslab.model import normalize
from addresslab.synthetic import LABELS, TEST, TEST_PLACES, TRAIN, TRAIN_PLACES, generate


class DataTests(unittest.TestCase):
    def test_unicode_cleanup_keeps_property_words(self):
        noisy = "   FL\u200b\u0430T\u00a0２０４,\nCedar—Heights  "
        self.assertEqual(normalize(noisy), "flat 0 cedar heights")
        self.assertEqual(normalize(noisy), normalize("Flat 77, Cedar Heights"))

    def test_split_is_reproducible_and_balanced(self):
        for split, n in (("train", 500), ("test", 100)):
            rows = generate(split)
            self.assertEqual(rows, generate(split))
            self.assertEqual(Counter(label for _, label in rows), {label: n for label in LABELS})

    def test_no_shared_templates_names_or_normalized_addresses(self):
        templates = {line for label in LABELS for line in TRAIN[label]}
        self.assertTrue(templates.isdisjoint(line for label in LABELS for line in TEST[label]))
        self.assertTrue(set(TRAIN_PLACES).isdisjoint(TEST_PLACES))
        train = {normalize(text) for text, _ in generate("train")}
        self.assertTrue(train.isdisjoint(normalize(text) for text, _ in generate("test")))
