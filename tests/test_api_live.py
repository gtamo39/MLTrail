"""Live checks on the real vault, opt-in: MLTRAIL_LIVE_TESTS=1. Public molecules only.

1. The chemprop worker gives the chemprop CLI's values, bit for bit in float32 (vault id 28).
2. The API, started on MLTrail's own config, gives for 20 public molecules the numbers of MLTrail's
   predict() + the shared post-processing, to < 1e-6 (the spec's parity check), for every model.
Slow (about 2 min): every chemprop predict() starts its own worker.

    MLTRAIL_LIVE_TESTS=1 OMP_NUM_THREADS=64 python -m unittest tests/test_api_live.py
"""
import json, os, subprocess, sys, tempfile, threading, time, unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import test_api` resolves

import numpy as np
import pandas as pd
import uvicorn

from mltrail import Registry
from mltrail.api import create_app
from mltrail.backends import ChempropWorker, align_features, load_model, resolve_checkpoint
from mltrail.config import default_config
from mltrail.featurizers import get_featurizer
from mltrail.postprocess import conf_recal, inverse_transform, tree_std, vote_margin
from test_api import _free_port, _request

LIVE = os.environ.get("MLTRAIL_LIVE_TESTS") == "1"
CP_ID = 28   # adme_hlm_cp: smiles + 200 DS_ descriptors
PUBLIC20 = ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCO",
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "c1ccccc1", "CN1CCC[C@H]1c1cccnc1", "O=C(O)c1ccccc1O",
            "CC(C)NCC(O)COc1cccc2ccccc12", "CN(C)C(=N)N=C(N)N", "C[C@H](N)C(=O)O", "c1ccc2ccccc2c1",
            "NC(=O)c1cccnc1", "CC(C)(C)NCC(O)c1ccc(O)c(CO)c1", "COc1ccc(cc1)C(=O)O",
            "CN1C(=O)CN=C(c2ccccc2)c2cc(Cl)ccc12", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
            "C1CCCCC1", "not_a_smiles", ""]
_CACHE = {}


def _reference(reg, config, spec, df):
    """ppty_predicted and ppty_confidence of one api entry from predict() and the shared functions."""
    entry = reg.details(spec["value_id"])
    out = reg.predict(spec["value_id"], df, smiles_column="smiles")
    if entry["model_type"].endswith("classification"):
        value = out["probability"].to_numpy(float)
        return value, vote_margin(value)

    # value: the endpoint's column, back to raw units
    if entry["framework"] == "chemprop":
        meta = json.loads((Path(entry["model_path"]) / "deploy_meta.json").read_text())
        value = inverse_transform(out[meta["tasks"][meta["target_index"]]], meta["transform"])
    else:
        value = inverse_transform(out["prediction"], load_model("sklearn", entry["model_path"])["transform"])

    # confidence: conf_recal of the RF tree spread
    rf = load_model("sklearn", reg.details(spec.get("confidence_id", spec["value_id"]))["model_path"])
    feats = get_featurizer("H237", config)(pd.DataFrame({"compound": range(len(df)), "smiles": df["smiles"]}))
    conf = conf_recal(tree_std(rf["model"], align_features(feats, rf["feature_cols"])), rf["calibration"])
    conf = pd.Series(conf, index=feats["compound"]).reindex(range(len(df))).to_numpy()
    return value, np.where(np.isnan(value), np.nan, conf)


def _build():
    """Start the API on the real vault, send the 20 molecules to every model, and compute the references."""
    if "built" in _CACHE:
        return _CACHE["built"]
    config = default_config()
    reg = Registry.from_config(config)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 300
    while not server.started and time.time() < deadline:
        time.sleep(0.2)

    body = [{"mol_id": f"p{i}", "mol_smi": s} for i, s in enumerate(PUBLIC20)]
    try:
        models = json.loads(_request(port, "/models")[1])
        api = {m["key"]: json.loads(_request(port, f"/models/{m['key']}/predict", body)[1]) for m in models}
    finally:
        server.should_exit = True
        thread.join(timeout=60)

    df = pd.DataFrame({"smiles": PUBLIC20})
    ref = {key: _reference(reg, config, spec, df) for key, spec in config["api"]["models"].items()}
    _CACHE["built"] = dict(config=config, models=models, api=api, ref=ref)
    return _CACHE["built"]


@unittest.skipUnless(LIVE, "live vault test: set MLTRAIL_LIVE_TESTS=1")
class TestWorkerMatchesCli(unittest.TestCase):
    """The worker against `chemprop predict` on the same input."""

    def test_float32_bits_equal_cli(self):
        """For 20 public molecules (+ their DS_ columns), worker values == CLI values in float32."""
        config, reg = default_config(), Registry.from_default()
        entry = reg.details(CP_ID)
        meta = json.loads((Path(entry["model_path"]) / "deploy_meta.json").read_text())
        feats = get_featurizer("H237", config)(pd.DataFrame({"compound": range(18), "smiles": PUBLIC20[:18]}))
        smiles, x_d = [PUBLIC20[i] for i in feats["compound"]], feats[meta["descriptor_cols"]]
        ckpt = resolve_checkpoint(entry["model_path"])

        # the CLI, from the same env as the worker
        with tempfile.TemporaryDirectory() as tmp:
            pd.concat([pd.DataFrame({"smiles": smiles}), x_d.reset_index(drop=True)], axis=1).to_csv(f"{tmp}/in.csv", index=False)
            cli = Path(config["chemprop"]["python"]).with_name("chemprop")
            subprocess.run([str(cli), "predict", "-i", f"{tmp}/in.csv", "-s", "smiles", "--model-path", str(ckpt),
                            "--preds-path", f"{tmp}/out.csv", "--accelerator", "cpu",
                            "--descriptors-columns", *meta["descriptor_cols"]], check=True, capture_output=True)
            cli_values = pd.read_csv(f"{tmp}/out.csv")[meta["tasks"]].to_numpy(np.float64)

        with ChempropWorker(config) as worker:
            worker.load(ckpt)
            values = np.array(worker.predict(ckpt, smiles, x_d.to_numpy()), dtype=float)
        # bit for bit in float32 (the CLI writes float32 as its shortest text)
        np.testing.assert_array_equal(values.astype(np.float32), cli_values.astype(np.float32))


@unittest.skipUnless(LIVE, "live vault test: set MLTRAIL_LIVE_TESTS=1")
class TestApiParityOnVault(unittest.TestCase):
    """The API on the real vault against MLTrail's own code."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()

    def test_every_configured_model_is_served(self):
        """GET /models lists every api.models key, each with the 7 contract keys."""
        # all configured models loaded
        self.assertEqual([m["key"] for m in self.b["models"]], list(self.b["config"]["api"]["models"]))
        # the 7 keys
        self.assertTrue(all(len(m) == 7 for m in self.b["models"]))

    def test_parity_below_1e6(self):
        """For every model, ppty_predicted and ppty_confidence equal the reference to < 1e-6, with the same nulls."""
        for key, (value, conf) in self.b["ref"].items():
            out = self.b["api"][key]
            got = np.array([np.nan if o["ppty_predicted"] is None else o["ppty_predicted"] for o in out])
            got_c = np.array([np.nan if o["ppty_confidence"] is None else o["ppty_confidence"] for o in out])
            # same values, same null rows (assert_allclose treats NaN == NaN)
            np.testing.assert_allclose(got, value, rtol=0, atol=1e-6, err_msg=f"{key} ppty_predicted")
            np.testing.assert_allclose(got_c, conf, rtol=0, atol=1e-6, err_msg=f"{key} ppty_confidence")

    def test_bad_smiles_are_null(self):
        """The last 2 molecules (not_a_smiles, "") are null on both keys for every model."""
        for key, out in self.b["api"].items():
            # both keys null on the 2 bad rows
            self.assertTrue(all(o["ppty_predicted"] is None and o["ppty_confidence"] is None for o in out[-2:]), key)


if __name__ == "__main__":
    unittest.main()
