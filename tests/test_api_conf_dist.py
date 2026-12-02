"""conf_dist: the served confidence adds chemical distance to the random-forest tree spread.

exp(-max(0, a + b*std + one coefficient per distance term) / rmse_cv). Each term is the
nearest-neighbour Tanimoto distance from the molecule to a block of training molecules the bundle
names in `ref_ids`; the API rebuilds those fingerprints at startup from the archived training set.

Public molecules, synthetic labels and an isolated temp vault — this test never touches project
data. The server starts once and every request runs once (`_build` / `_CACHE`), so assertions can
be tweaked without re-running it.

Three models, to cover the resolution rule:
  ok      -> a full distance calibration           -> serves conf_dist
  nodist  -> no conf_terms at all                  -> degrades to conf_recal
  partial -> conf_terms, but ref_ids names a       -> degrades to conf_recal
             compound the archive does not hold

Run from the repo root:
    python -m unittest discover -s tests
"""
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import helpers` resolves

import numpy as np
import pandas as pd
import uvicorn

import helpers
from mltrail.api import create_app
from mltrail.backends import align_features, load_model
from mltrail.featurizers import get_featurizer
from mltrail.postprocess import conf_dist, conf_recal, morgan_bits, nn_tanimoto_dist, tree_std
from test_api import _free_port, _request

FEATURES = "H236"                                   # has the F* Morgan block the distances need
BASE = {"rmse_cv": 0.5, "recal_a": -0.1, "recal_b": 0.8}
DIST = {**BASE, "conf_terms": ["d_train"], "conf_coefs": [-0.05, 0.7, 0.9]}
QUERY = ["CC(=O)Nc1ccc(O)cc1", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "not_a_smiles"]
REF = ["C_0", "C_1", "C_2"]                         # the training compounds d_train measures against
_CACHE = {}


def _build():
    """Register three models in a temp vault, serve them, and compute the reference confidences."""
    if "built" in _CACHE:
        return _CACHE["built"]
    tmp = Path(tempfile.mkdtemp())
    config = helpers.make_config(tmp)
    reg = helpers.new_registry(tmp)
    train = helpers.public_train_df().assign(label=np.arange(len(helpers.PUBLIC_SMILES), dtype=float))

    ids = {}
    for name, calib, ref_ids in [("ok", DIST, {"d_train": REF}),
                                 ("nodist", BASE, {}),
                                 ("partial", DIST, {"d_train": REF + ["C_missing"]})]:
        path = helpers.train_artifact(config, tmp, name, features_type=FEATURES,
                                      calibration=calib, ref_ids=ref_ids, transform="identity")
        ids[name] = helpers.register(reg, model=path, features_type=FEATURES, experiment_name=f"d_{name}",
                                     training_set=train, smiles_column="smiles",
                                     compound_id_column="compound", label_column="label")
    config["api"] = {"max_batch": 1000,
                     "confidence_text": {"conf_recal": "RECAL SENTENCE",
                                         "conf_dist": "DIST SENTENCE with <terms> inside"},
                     "models": {k: {"name": k, "unit": "u", "value_id": v, "confidence": "conf_dist"}
                                for k, v in ids.items()}}

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    body = [{"mol_id": f"q{i}", "mol_smi": s} for i, s in enumerate(QUERY)]
    try:
        listed = json.loads(_request(port, "/models")[1])
        served = {k: json.loads(_request(port, f"/models/{k}/predict", body)[1]) for k in ids}
    finally:
        server.should_exit = True
        thread.join(timeout=30)

    # the reference: the same arithmetic, computed here from the bundle
    bundle = load_model("sklearn", reg.details(ids["ok"])["model_path"])
    feats = get_featurizer(FEATURES, config)(
        pd.DataFrame({"compound": np.arange(len(QUERY)), "smiles": QUERY}))
    X = align_features(feats, bundle["feature_cols"])
    std = tree_std(bundle["model"], X)
    dist = nn_tanimoto_dist(feats[[c for c in feats.columns if c.startswith("F")]].to_numpy(np.uint8),
                            morgan_bits(train.set_index("compound").loc[REF, "smiles"].tolist()))
    want = lambda fn_: pd.Series(fn_, index=feats["compound"]).reindex(range(len(QUERY))).to_numpy()

    _CACHE["built"] = dict(listed={m["key"]: m for m in listed}, served=served, ids=ids, dist=dist,
                           ref_dist=want(conf_dist(std, {"d_train": dist}, DIST)),
                           ref_recal=want(conf_recal(std, BASE)))
    return _CACHE["built"]


class TestApiConfDist(unittest.TestCase):
    """A model whose bundle carries conf_terms and ref_ids must be served with the distance terms."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()

    @staticmethod
    def _conf(rows):
        """ppty_confidence of a response, as an array with None read as NaN."""
        return np.array([np.nan if r["ppty_confidence"] is None else r["ppty_confidence"] for r in rows], float)

    def test_served_confidence_is_the_distance_formula(self):
        """Input: molecules whose bundle carries conf_terms + ref_ids. Expect: exactly
        conf_dist(tree_std, nearest-neighbour distance, calibration), to float precision. The API
        must not re-derive, re-scale or re-order anything."""
        got = self._conf(self.b["served"]["ok"])
        diff = float(np.nanmax(np.abs(got - self.b["ref_dist"])))
        # the served number IS postprocess.conf_dist
        self.assertLess(diff, 1e-12, f"max |api - conf_dist| = {diff:.3g}")

    def test_the_distance_terms_actually_change_the_answer(self):
        """Rationale: without this, the test above would still pass if conf_dist quietly ignored the
        distances. Expect: the served confidence differs from conf_recal on the same molecules."""
        gap = float(np.nanmax(np.abs(self._conf(self.b["served"]["ok"]) - self.b["ref_recal"])))
        # the distance term moves the answer by a visible amount
        self.assertGreater(gap, 1e-3, f"max |conf_dist - conf_recal| = {gap:.3g}")
        # and the distances are not all identical, so the term carries real information
        self.assertGreater(float(np.std(self.b["dist"])), 1e-6)

    def test_a_bundle_without_conf_terms_degrades_to_conf_recal(self):
        """Input: config asks for conf_dist, but the bundle carries only recal_a/recal_b/rmse_cv.
        Expect: the endpoint still loads and serves conf_recal. Dropping it would take a working
        endpoint off the hub because of a calibration it never had."""
        got = self._conf(self.b["served"]["nodist"])
        # the endpoint is served, not dropped
        self.assertEqual(len(got), len(QUERY))
        # with the uq_std-only line
        self.assertLess(float(np.nanmax(np.abs(got - self.b["ref_recal"]))), 1e-12)

    def test_an_incomplete_reference_block_degrades_to_conf_recal(self):
        """Input: conf_terms present, but ref_ids names a compound the archived training set does not
        hold. Expect: conf_recal. A SHORTER reference block would shift every distance off the plane
        the calibration was fitted on, so the confidence would be wrong without saying so."""
        got = self._conf(self.b["served"]["partial"])
        # a partial block is refused in favour of the formula that needs no block
        self.assertLess(float(np.nanmax(np.abs(got - self.b["ref_recal"]))), 1e-12)

    def test_get_models_reports_the_formula_actually_served(self):
        """Expect: the `confidence` sentence names conf_dist with its terms filled in for the model
        that got them, and the conf_recal sentence for the two that degraded. A hub client reads this
        sentence, so it must never describe a formula the endpoint does not use."""
        listed = self.b["listed"]
        # the served model names its own terms
        self.assertEqual(listed["ok"]["confidence"], "DIST SENTENCE with d_train inside")
        # the degraded ones advertise conf_recal
        self.assertEqual(listed["nodist"]["confidence"], "RECAL SENTENCE")
        self.assertEqual(listed["partial"]["confidence"], "RECAL SENTENCE")

    def test_an_unparseable_smiles_stays_null(self):
        """Expect: the bad SMILES in the request gets null for both value and confidence, and the
        good ones are unaffected. The distance terms must not shift the rows."""
        rows = self.b["served"]["ok"]
        # one row back per request object, in order
        self.assertEqual([r["mol_id"] for r in rows], [f"q{i}" for i in range(len(QUERY))])
        # the unparseable molecule is null on both fields
        self.assertIsNone(rows[-1]["ppty_predicted"])
        self.assertIsNone(rows[-1]["ppty_confidence"])
        # and every other molecule got a confidence
        self.assertEqual(int(np.isnan(self._conf(rows)[:-1]).sum()), 0)


class TestConfDistParity(unittest.TestCase):
    """MLTrail's distance code must match the ADME_ML implementation it was ported from."""

    ADME = "/home/gtamo/ADME_ML"

    @unittest.skipUnless(os.path.isdir(ADME), "ADME_ML is not on this machine")
    def test_matches_the_adme_ml_implementation(self):
        """Rationale: the ADME webapp and this API serve the SAME vault models. If the two copies of
        the formula drift, one compound gets two different confidences. Public molecules only."""
        sys.path.insert(0, self.ADME)
        import python.functions as fn
        smiles = helpers.PUBLIC_SMILES
        # the fingerprints are bit-for-bit identical
        self.assertTrue(np.array_equal(morgan_bits(smiles), fn.morgan_bits(smiles)))
        q, r = morgan_bits(smiles), morgan_bits(QUERY[:3])
        # so is the nearest-neighbour distance
        self.assertTrue(np.array_equal(nn_tanimoto_dist(q, r), fn.nn_tanimoto_dist(q, r)))

        rng = np.random.default_rng(0)
        std, d = rng.random(len(smiles)), rng.random(len(smiles))
        mine = conf_dist(std, {"d_train": d}, DIST)
        theirs = fn.conf_from_terms(pd.DataFrame({"uq_std": std, "d_train": d}), DIST)
        # the confidence agrees to float noise (the two build the design matrix differently)
        self.assertLess(float(np.max(np.abs(mine - theirs))), 1e-12)


if __name__ == "__main__":
    unittest.main()
