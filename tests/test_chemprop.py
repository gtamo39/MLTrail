"""chemprop backend + end-to-end predict tests. The chemprop worker is MOCKED (no chemprop env /
real model needed): a fake `ChempropWorker.call` answers load and predict requests the way the
worker does, so the whole register -> predict path is exercised deterministically.

Run from the repo root:
    python -m unittest discover -s tests
or:
    python tests/test_chemprop.py
"""
import os, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import helpers` resolves

import helpers
from mltrail import Registry
from mltrail.backends import ChempropWorker, resolve_checkpoint
from mltrail.featurizers import get_featurizer

TARGETS = ["hlm", "mlm", "rlm"]
REQUESTS = []   # every request the fake worker received, in order
_CACHE = {}


def _ds_columns(n=3):
    """The first n DS_ column names of H237, or None when descriptastorus is missing."""
    try:
        feats = get_featurizer("H237", {})(helpers.public_train_df())
    except ImportError:
        return None
    return [c for c in feats.columns if c.startswith("DS_")][:n]


def _build():
    """Register a SMILES-only and a smiles+DS chemprop model, and predict both once with the fake worker."""
    if "built" in _CACHE:
        return _CACHE["built"]
    tmp = Path(tempfile.mkdtemp())
    config = helpers.make_config(tmp)
    reg = Registry.from_config(config)
    csv = helpers.write_csv(tmp)   # P1..P4, one INVALID SMILES
    dcols = _ds_columns()

    model_dir = helpers.chemprop_dir(tmp, "clearance")
    mid = helpers.register(reg, str(model_dir), model_type="multitask_regression",
                           framework="chemprop", features_type="smiles",
                           experiment_name="adme_mt_clearance", target_columns=TARGETS)
    ds_mid = None if dcols is None else helpers.register(
        reg, str(helpers.chemprop_dir(tmp, "clearance_ds", {"descriptor_cols": dcols, "target_index": 1})),
        model_type="multitask_regression", framework="chemprop", features_type="smiles+DS",
        experiment_name="adme_mt_clearance_ds", target_columns=TARGETS)

    orig, ChempropWorker.call = ChempropWorker.call, helpers.fake_chemprop_call(REQUESTS)
    try:
        preds = reg.predict(mid, csv, smiles_column="smi", compound_id="cid")
        n_plain = len(REQUESTS)
        preds_ds = None if ds_mid is None else reg.predict(ds_mid, csv, smiles_column="smi", compound_id="cid")
    finally:
        ChempropWorker.call = orig
    _CACHE["built"] = dict(reg=reg, mid=mid, model_dir=model_dir, preds=preds, preds_ds=preds_ds,
                           dcols=dcols, requests=REQUESTS[:n_plain], requests_ds=REQUESTS[n_plain:])
    return _CACHE["built"]


class TestChempropBackend(unittest.TestCase):
    """resolve_checkpoint + the requests the worker gets."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()

    def test_resolve_checkpoint_prefers_pt_in_dir(self):
        """A model directory resolves to its exported best*.pt (not a raw .ckpt)."""
        ckpt = resolve_checkpoint(self.b["model_dir"])
        # the exported .pt is chosen over lightning .ckpt files
        self.assertEqual(ckpt.suffix, ".pt")

    def test_resolve_checkpoint_accepts_file(self):
        """A checkpoint file path is returned verbatim."""
        f = self.b["model_dir"] / "model_0" / "best.pt"
        # an explicit file path passes through unchanged
        self.assertEqual(resolve_checkpoint(f), f)

    def test_resolve_checkpoint_missing_raises(self):
        """A directory with no checkpoint raises FileNotFoundError."""
        empty = Path(tempfile.mkdtemp())
        # no .pt/.ckpt under the dir -> explicit error
        with self.assertRaises(FileNotFoundError):
            resolve_checkpoint(empty)

    def test_worker_gets_load_then_predict(self):
        """predict() loads the vault copy's best.pt once, then sends every SMILES of the file with no descriptors."""
        load, pred = self.b["requests"]
        best = str(resolve_checkpoint(self.b["reg"].details(self.b["mid"])["model_path"]))
        # one load of the exported checkpoint, then one predict on the same checkpoint
        self.assertEqual((load["op"], load["path"], pred["op"], pred["path"]), ("load", best, "predict", best))
        # a SMILES-only model sends all 4 rows (the worker nulls the bad one) and no x_d
        self.assertEqual((len(pred["smiles"]), pred["x_d"]), (4, None))


class TestChempropPredict(unittest.TestCase):
    """End-to-end registry.predict for chemprop multitask models (mocked worker)."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()

    def test_output_schema_multitask(self):
        """Output is smiles, compound, then one column per target endpoint (renamed from the worker's)."""
        out = self.b["preds"]
        # spec order: identifiers first, then every target column
        self.assertEqual(list(out.columns), ["smiles", "compound", *TARGETS])
        # one row per input row (4)
        self.assertEqual(len(out), 4)

    def test_invalid_smiles_gives_null_across_targets(self):
        """The unparseable SMILES row is null for every target; the 3 valid rows are predicted."""
        out = self.b["preds"]
        bad = out.loc[out["smiles"] == "not_a_smiles", TARGETS]
        # invalid row is null across all targets
        self.assertTrue(bad.isna().all(axis=None))
        # exactly the 3 valid molecules are scored on every target
        self.assertEqual(int(out[TARGETS].notna().all(axis=1).sum()), 3)

    def test_targets_distinct(self):
        """Each target column is populated independently (not a single value broadcast)."""
        out = self.b["preds"].dropna(subset=TARGETS)
        # the three endpoint columns are not all identical
        self.assertFalse((out["hlm"] == out["rlm"]).all())

    def test_descriptor_columns_sent(self):
        """A smiles+DS model sends the 3 featurized rows with their deploy_meta DS_ columns, and nulls the bad row."""
        if self.b["preds_ds"] is None:
            self.skipTest("descriptastorus not installed")
        pred = self.b["requests_ds"][-1]
        # H237 drops the bad SMILES before the worker: 3 rows, one x_d row each, one value per DS_ column
        self.assertEqual((len(pred["smiles"]), len(pred["x_d"]), len(pred["x_d"][0])), (3, 3, len(self.b["dcols"])))
        # the bad row still comes back, with nulls
        self.assertEqual(int(self.b["preds_ds"][TARGETS].isna().all(axis=1).sum()), 1)


if __name__ == "__main__":
    unittest.main()
