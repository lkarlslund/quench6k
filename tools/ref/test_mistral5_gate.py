"""Run with python -m unittest discover -s tools/ref -p test_mistral5_gate.py."""
import json
import pathlib
import tempfile
import unittest

import numpy as np

from mistral5_gate import comp, load


class GateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stem = pathlib.Path(tmp.name) / "scores"
        self.meta = dict(format="oracle.distributions/1", mode="teacher_forced",
                         positions=3, prompt_len=2, top_k=2)
        self.ids = np.array([[1, 2], [2, 1], [1, 2]], dtype="<i4")
        self.logits = np.array([[2, 1], [1, 0], [3, 1]], dtype="<f4")

    def scores(self, trailing=b""):
        self.stem.with_suffix(".json").write_text(json.dumps(self.meta))
        self.stem.with_suffix(".bin").write_bytes(
            np.array([3, 2, 4, 1, 1, 3], dtype="<f4").tobytes()
            + self.ids.tobytes() + self.logits.tobytes() + trailing)
        return load(self.stem)

    def test_completion_includes_first_prediction(self):
        a = self.scores()
        self.logits[0, 0] += 0.1
        self.logits[1, 0] += 0.1
        result = comp(a, self.scores())
        self.assertEqual(result["positions"], 2)
        self.assertEqual(result["worst_position"], 1)
        self.assertNotEqual(result["mean_kl"], 0)

    def test_rejects_mismatched_metadata(self):
        a = self.scores()
        for key, value in (("positions", 2), ("prompt_len", 1), ("top_k", 1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                b = dict(a, meta={**a["meta"], key: value})
                comp(a, b)

    def test_corrupt_rows_even_in_prompt(self):
        with self.assertRaises(ValueError):
            self.scores(b"x")
        self.ids[0, 0] = 2
        with self.assertRaises(ValueError):
            self.scores()
        self.ids[0, 0] = 1
        self.logits[0, 1] = np.nan
        with self.assertRaises(ValueError):
            self.scores()

    def test_sequence_and_target_ranking(self):
        self.scores()
        sequence = dict(tokens=[0, 2, 2, 1], prompt_len=2)
        load(self.stem, sequence)
        with self.assertRaises(ValueError):
            load(self.stem, dict(tokens=[0, 2, 2], prompt_len=2))
        with self.assertRaises(ValueError):
            load(self.stem, dict(tokens=[0, 2, 2, 2], prompt_len=2))


if __name__ == "__main__":
    unittest.main()
