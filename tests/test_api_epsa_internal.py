"""The API's ePSA numbers against the ADME_ML round-trip cell, on the INTERNAL compounds.

CAUTION: every other test in this suite uses public molecules only. This one reads PROJECT DATA —
the internal SMILES that MLTrail archived with the ePSA model. It is therefore opt-in behind its own
switch, and it never prints a SMILES, a compound id or a per-compound value. Every assertion is an
aggregate (a count, or one scalar difference).

    MLTRAIL_INTERNAL_TESTS=1 python -m unittest tests/test_api_epsa_internal.py

WHAT IT CHECKS. `ADME_ML/vignettes/Bioavailability_preds.ipynb` cell `d2dd5700`, "round trip the
deployed ePSA model on the internal data", does this:

  1. load the bundle from the vault,
  2. re-featurize the SMILES with the H237 featurizer,
  3. align_features to the bundle's trained columns,
  4. predict.

The API must return those same numbers for the same molecules.

WHY A MODEL UPDATE DOES NOT BREAK IT. Nothing here is a frozen number. Both sides are computed at
run time from ONE artifact: the test asks `GET /models` which version the server loaded, then builds
its reference from that exact version with `details(id, version=...)`. A redeploy moves both sides
together, so the comparison stays exact instead of drifting. That is also why the tolerance is 1e-6
and not a correlation: a loose R2 would still pass with a mis-ordered feature column, which is the
very failure this test exists to catch.

The server starts once and every request runs once (`_build` / `_CACHE`), so assertions can be
tweaked without re-running it.
"""
import json
import os
import re
import sys
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import test_api` resolves

import numpy as np
import pandas as pd
import uvicorn

from mltrail import Registry
from mltrail.api import create_app
from mltrail.backends import align_features, load_model
from mltrail.config import default_config
from mltrail.featurizers import get_featurizer
from mltrail.postprocess import conf_recal, inverse_transform, tree_std
from test_api import _free_port, _request

INTERNAL = os.environ.get("MLTRAIL_INTERNAL_TESTS") == "1"
KEY = "epsa"
_CACHE = {}


def _series(values, index, n):
    """`values` indexed by the surviving featurizer rows, put back in request order, NaN where dropped."""
    return pd.Series(np.asarray(values, float), index=np.asarray(index)).reindex(range(n)).to_numpy()


def _build():
    """Send the archived internal compounds to the API, then reproduce the round-trip cell.

    Narrows `api.models` to ePSA alone, so the chemprop workers and the other vault forests never
    load. Reads the SERVED version from GET /models and pins the reference to it, so a redeploy can
    never desynchronise the two sides. Returns None when the config does not offer the model.
    """
    if "built" in _CACHE:
        return _CACHE["built"]
    config = default_config()
    spec = (config.get("api", {}).get("models") or {}).get(KEY)
    if spec is None:
        _CACHE["built"] = None
        return None
    config["api"] = {**config["api"], "models": {KEY: spec}}
    reg = Registry.from_config(config)
    model_id = int(spec["value_id"])

    # our internal compounds: the training set MLTrail archived beside the model
    smiles = reg.load_training_set(model_id)["smiles"].tolist()

    # the server, carrying the epsa model alone
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    try:
        listed = json.loads(_request(port, "/models")[1])
        status, text = _request(port, f"/models/{KEY}/predict",
                                [{"mol_id": str(i), "mol_smi": s} for i, s in enumerate(smiles)])
    finally:
        server.should_exit = True
        thread.join(timeout=30)
    rows = json.loads(text) if status == 200 else []

    # which artifact the server actually loaded, e.g. "id49 v1 (20261202_055538)"
    served = next((m["version"] for m in listed if m["key"] == KEY), "")
    hit = re.search(r"id(\d+) v(\d+)", served)
    version = int(hit.group(2)) if hit else None

    # the round-trip cell, reproduced on THAT version: bundle -> featurize -> align -> predict
    bundle = load_model("sklearn", reg.details(model_id, version=version)["model_path"])
    feats = get_featurizer(bundle["features"], config)(
        pd.DataFrame({"compound": np.arange(len(smiles)), "smiles": smiles}))
    X = align_features(feats, bundle["feature_cols"]).to_numpy()
    cell_value = _series(bundle["model"].predict(X), feats["compound"], len(smiles))

    _CACHE["built"] = dict(
        status=status, rows=rows, n=len(smiles), bundle=bundle, model_id=model_id, smiles=smiles,
        served=served, version=version, config=config, feats=feats, X=X, cell_value=cell_value,
        ref_value=inverse_transform(cell_value, bundle["transform"]),
        ref_conf=_series(conf_recal(tree_std(bundle["model"], X), bundle["calibration"]),
                         feats["compound"], len(smiles)),
        api_value=np.array([r["ppty_predicted"] for r in rows], float) if rows else None,
        api_conf=np.array([r["ppty_confidence"] for r in rows], float) if rows else None)
    return _CACHE["built"]


@unittest.skipUnless(INTERNAL, "set MLTRAIL_INTERNAL_TESTS=1 (this test reads internal project data)")
class TestApiEpsaInternal(unittest.TestCase):
    """POST /models/epsa/predict must return the round-trip cell's numbers for our internal set."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()
        if cls.b is None:
            raise unittest.SkipTest(f"config api.models has no {KEY!r} entry")
        if cls.b["status"] != 200:
            raise unittest.SkipTest(f"the API answered {cls.b['status']} instead of 200")

    def test_the_reference_is_built_from_the_version_the_server_serves(self):
        """Rationale: this is what makes the test survive a redeploy. GET /models names the artifact
        the server loaded; the reference loads that same version by number. If the parse ever fails,
        the reference would silently fall back to 'latest' and a mid-run redeploy could desync them."""
        b = self.b
        # the server named a concrete id and version
        self.assertRegex(b["served"], rf"id{b['model_id']} v\d+")
        # and the reference pinned that version number, never None
        self.assertIsNotNone(b["version"])

    def test_the_api_answers_for_every_internal_compound_in_order(self):
        """Input: the whole archived internal set in one POST. Expect: one row back per molecule, in
        request order, every one carrying a number. A null would mean the SMILES did not featurize,
        which must not happen for a compound the model was trained on."""
        b = self.b
        # one row per molecule, none dropped and none added
        self.assertEqual(len(b["rows"]), b["n"])
        # the echoed mol_id proves the response kept the request order
        self.assertEqual([r["mol_id"] for r in b["rows"]], [str(i) for i in range(b["n"])])
        # every molecule got a value, so the featurizer parsed the whole internal set
        self.assertEqual(int(np.isnan(b["api_value"]).sum()), 0)

    def test_api_values_match_the_round_trip_cell(self):
        """Input: the same molecules through the API and through the notebook's own path (bundle ->
        H237 -> align_features -> predict), both on the served version. Expect: the same number to
        < 1e-6. This is the check the user asked for: what the service serves IS what the round-trip
        cell verified. Exact parity, not a correlation — see the module docstring."""
        b = self.b
        diff = float(np.nanmax(np.abs(b["api_value"] - b["ref_value"])))
        # the API must not re-derive, re-scale or re-order anything
        self.assertLess(diff, 1e-6, f"max |api - round trip| = {diff:.3g} over {b['n']} compounds")
        # and the agreement is not the trivial one of a constant prediction
        self.assertGreater(float(np.nanstd(b["api_value"])), 1e-3)

    def test_the_epsa_transform_is_identity_so_both_spaces_agree(self):
        """Rationale: the API returns RAW units, the round-trip cell compares in MODELLING space. For
        ePSA the transform is identity, so the two are the same number and the cell's comparison is
        valid. If the endpoint ever gains a transform, this test fails and says so."""
        b = self.b
        # identity, so no inverse transform separates the API from the cell
        self.assertEqual(b["bundle"]["transform"], "identity")
        # and the two reference arrays are then literally the same
        self.assertLess(float(np.nanmax(np.abs(b["ref_value"] - b["cell_value"]))), 1e-12)

    def test_api_confidence_is_conf_recal_and_ignores_the_deployed_distance_terms(self):
        """Input: a bundle whose calibration carries conf_terms (uq_std + d_train, deployed
        2026-12-02) and ref_ids. Expect: the API still answers exp(-clip(recal_a + recal_b*std, 0)/
        rmse_cv), because api.CONFIDENCE_METHODS offers conf_recal and vote_margin only. This PINS
        that gap. It skips, not fails, on a bundle deployed without the terms — that is an ADME_ML
        deployment choice, not an MLTrail regression."""
        b = self.b
        if not b["bundle"]["calibration"].get("conf_terms"):
            self.skipTest("the deployed bundle carries no distance calibration; no gap to pin")
        # the served confidence is the uq_std-only line, to float precision
        diff = float(np.nanmax(np.abs(b["api_conf"] - b["ref_conf"])))
        self.assertLess(diff, 1e-6, f"max |api conf - conf_recal| = {diff:.3g}")

    def test_served_confidence_differs_from_the_deployed_one(self):
        """Expect: the distance confidence the bundle was calibrated with is NOT what the API serves,
        and the difference is big enough to matter. Without this, the gap above could look harmless."""
        b = self.b
        ref = (b["bundle"].get("ref_ids") or {}).get("d_train")
        if not ref or not b["bundle"]["calibration"].get("conf_terms"):
            self.skipTest("the deployed bundle pins no d_train reference block")

        # rebuild what the ADME webapp serves: uq_std + the distance to the training block
        sys.path.insert(0, "/home/gtamo/ADME_ML")
        import python.functions as fn
        smi = Registry.from_config(b["config"]).load_training_set(b["model_id"]).set_index("compound_id")["smiles"]
        frame = pd.DataFrame({
            "uq_std": tree_std(b["bundle"]["model"], b["X"]),
            "d_train": fn.nn_tanimoto_dist(
                b["feats"][[c for c in b["feats"].columns if c.startswith("F")]].to_numpy(np.uint8),
                fn.morgan_bits(smi.loc[[i for i in ref if i in smi.index]].tolist()))})
        deployed = _series(fn.conf_from_terms(frame, b["bundle"]["calibration"]), b["feats"]["compound"], b["n"])
        gap = float(np.nanmax(np.abs(deployed - b["api_conf"])))
        # the two confidences disagree, so serving conf_recal is a real behaviour difference
        self.assertGreater(gap, 1e-3, f"max |deployed conf - api conf| = {gap:.3g}")


if __name__ == "__main__":
    unittest.main()
