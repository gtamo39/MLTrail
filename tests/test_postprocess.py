"""Tests for the shared post-processing: inverse transforms and confidences.

Synthetic numbers + a tiny forest trained on public molecules (helpers) — no project data.

Run from the repo root:
    python -m unittest discover -s tests
or:
    python tests/test_postprocess.py
"""
import os, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import helpers` resolves

import joblib
import numpy as np

import helpers
from mltrail.featurizers import get_featurizer
from mltrail.postprocess import conf_recal, inverse_transform, tree_std, vote_margin

CALIB = {"rmse_cv": 0.5, "recal_a": -0.1, "recal_b": 0.8}


class TestInverseTransform(unittest.TestCase):
    """Modelling space -> raw units."""

    def test_log10(self):
        """log10 space -> raw: 2 becomes 100 (e.g. log10 uM -> uM)."""
        # 10 ** 2
        self.assertEqual(float(inverse_transform([2.0], "log10")[0]), 100.0)

    def test_identity(self):
        """identity (logd) returns the values unchanged."""
        # no change
        np.testing.assert_array_equal(inverse_transform([-1.5, 3.2], "identity"), [-1.5, 3.2])

    def test_logit_pct(self):
        """logit(% unbound) -> % unbound: 0 gives 50 %, and every value stays inside (0, 100)."""
        out = inverse_transform([0.0, -3.0, 3.0], "logit_pct")
        # logit 0 is the midpoint
        self.assertEqual(float(out[0]), 50.0)
        # a percentage, never 0 or 100
        self.assertTrue(((out > 0) & (out < 100)).all())

    def test_unknown_transform_raises(self):
        """An unknown transform name raises KeyError instead of a silent default."""
        # no fallback for a name we do not know
        with self.assertRaises(KeyError):
            inverse_transform([1.0], "log2")


class TestConfidence(unittest.TestCase):
    """tree_std, conf_recal and vote_margin."""

    @classmethod
    def setUpClass(cls):
        tmp = Path(tempfile.mkdtemp())
        path = helpers.train_artifact(helpers.make_config(tmp), tmp, "rf", "regression", "MF_2048")
        cls.model = joblib.load(path)["model"]
        cls.X = get_featurizer("MF_2048", {})(helpers.public_train_df()).drop(columns="compound").astype("float32")
        cls.std = tree_std(cls.model, cls.X)

    def test_tree_std_matches_per_tree_spread(self):
        """tree_std is the numpy std (ddof 0) of the per-tree predictions, one value per row."""
        per_tree = np.stack([t.predict(self.X.to_numpy()) for t in self.model.estimators_])
        # same numbers as the explicit per-tree computation
        np.testing.assert_array_equal(self.std, per_tree.std(axis=0))
        # one spread per input row
        self.assertEqual(self.std.shape, (len(self.X),))

    def test_conf_recal_formula(self):
        """conf_recal = exp(-max(0, a + b*std) / rmse_cv), inside (0, 1]."""
        std = np.array([0.0, 0.1, 1.0, 5.0])
        out = conf_recal(std, CALIB)
        # the closed form
        np.testing.assert_allclose(out, np.exp(-np.clip(-0.1 + 0.8 * std, 0, None) / 0.5))
        # a confidence: above 0, at most 1
        self.assertTrue(((out > 0) & (out <= 1)).all())

    def test_conf_recal_negative_intercept_gives_one(self):
        """With recal_a < 0, a spread below -a/b clips the residual to 0, so the confidence is exactly 1.0."""
        # 0.8 * 0.1 - 0.1 < 0 -> clipped -> exp(0)
        self.assertEqual(float(conf_recal([0.1], CALIB)[0]), 1.0)

    def test_conf_recal_falls_with_spread(self):
        """With recal_b > 0, a larger tree spread gives a lower confidence."""
        out = conf_recal([0.2, 0.5, 1.0], CALIB)
        # strictly decreasing
        self.assertTrue((np.diff(out) < 0).all())

    def test_vote_margin(self):
        """vote_margin is 0 at p = 0.5 and 1 at p = 0 or 1."""
        # undecided vote, unanimous votes, a 75/25 vote
        np.testing.assert_allclose(vote_margin([0.5, 0.0, 1.0, 0.75]), [0.0, 1.0, 1.0, 0.5])


if __name__ == "__main__":
    unittest.main()
