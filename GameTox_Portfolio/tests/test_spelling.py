"""Public examples, distinct from the private development benchmark."""
import unittest

import numpy as np

from src.predict import classify, load_model
from src.spelling import recover_spelling


class RecoveryTests(unittest.TestCase):
    def test_recovery(self):
        cases = {
            "12fc3k": "fuck", "you 47f9ck!": "you fuck!", "12fc3king": "fucking",
            "f**k": "fuck", "f@ck": "fuck", "f.u.c.k": "fuck", "f u c k": "fuck",
            "FＵＣＫ": "fuck", "f\u200buck": "fuck", "fūck": "fuck",
            "n@@b": "noob", "n0.0.b": "noob", "n о о b": "noob",
            "ѕh1t": "shit", "b!tch": "bitch", "5h1t": "shit", "1d10t": "idiot",
            "n000b and fuuuuck": "noob and fuck", "12sh3t": "shit",
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(recover_spelling(text), expected)
                self.assertEqual(recover_spelling(expected), expected)

    def test_conservative_matches(self):
        for text in (
            "12 kills", "3v3", "12fc3", "12cn3t", "gg 12/3/1", "c4rry", "12 clock",
            "nice sh0t", "sh0t12", "12sh0t", "n00bmaster", "12fc3kit", "class",
            "passive", "f1 key", "assassin", "1234567fck", "日本語", "n" + "0" * 100 + "b",
        ):
            with self.subTest(text=text):
                self.assertEqual(recover_spelling(text), text)

    def test_blank_input(self):
        for batch in ([], ["\u200b"], ["nice", "  "]):
            with self.assertRaises(ValueError):
                classify(None, batch)

    def test_model_decides(self):
        class CleanModel:
            classes_ = [0, 1, 2]

            def predict_proba(self, texts):
                self.texts = texts
                return np.tile([0.90, 0.07, 0.03], (len(texts), 1))

        model = CleanModel()
        rows, _ = classify(model, iter(["12fc3k", "gg", "n@@b"]))
        self.assertEqual(model.texts, ["12fc3k", "gg", "n@@b", "fuck", "noob"])
        self.assertEqual(rows.toxic.tolist(), [False, False, True])
        self.assertEqual(rows.decision_source.tolist(), ["recovered", "model", "rule"])

    def test_deployed_models(self):
        disguised = ["12fc3k", "47f9ck", "f**k", "n@@b", "n0.0.b", "s h 1 t", "b!tch"]
        normal = ["3v3", "gg 3v3", "12 kills", "12 kills 3 assists", "gg wp", "nice sh0t"]
        messages = disguised + normal
        for mode in ("Dual normalization", "Balanced", "Lightweight"):
            with self.subTest(mode=mode):
                model = load_model(mode)
                rows, _ = classify(model, messages)
                np.testing.assert_allclose(rows[["p0", "p1", "p2"]], model.predict_proba(messages))
                np.testing.assert_array_equal(rows["class"], model.predict(messages))
                np.testing.assert_array_equal(rows.scan_class, model.predict(rows.model_input))
                self.assertEqual(rows.toxic.tolist(), [True]*len(disguised) + [False]*len(normal))
                self.assertEqual(rows.decision_source.iloc[0], "recovered")
