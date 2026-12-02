"""ML_Hub_API contract tests: uvicorn in a thread, plain urllib requests (no httpx needed).

Tiny models trained on public molecules (helpers); the chemprop worker is MOCKED. The server
starts and every request runs ONCE (see _build / _CACHE); each test only asserts on the cached
responses, so assertions can be tweaked without re-running.

Run from the repo root:
    python -m unittest discover -s tests
or:
    python tests/test_api.py
"""
import json, logging, os, socket, sys, tempfile, threading, time, unittest, urllib.error, urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import helpers` resolves

import numpy as np
import pandas as pd
import uvicorn

import helpers
from mltrail import Registry
from mltrail.api import create_app
from mltrail.backends import ChempropWorker, align_features, load_model
from mltrail.featurizers import get_featurizer
from mltrail.postprocess import conf_recal, inverse_transform, tree_std

CALIB = {"rmse_cv": 0.5, "recal_a": -0.1, "recal_b": 0.8}
PUBLIC = ["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "Cn1cnc2c1c(=O)n(C)c(=O)n2C", "CCO"]   # paracetamol, aspirin, caffeine, ethanol
MIXED = [{"mol_id": "t1", "mol_smi": PUBLIC[0], "batch": "b7"},     # an extra key, to echo
         {"mol_id": "t2", "mol_smi": "not_a_smiles"},
         {"mol_id": "t3", "mol_smi": ""},
         {"mol_id": "t4", "mol_smi": "   "},
         {"mol_id": "t5", "mol_smi": PUBLIC[2]}]
SECRET = [{"mol_id": "secret_id_7", "mol_smi": s} for s in ["C1CC(", "not_a_smiles_xyz", PUBLIC[1]]]   # never in the log
_CACHE = {}


def _free_port():
    """A TCP port that is free on 127.0.0.1 now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _request(port, path, body=None):
    """(HTTP status, response text) of a GET (no body) or a POST of `body` as JSON."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def _with_stderr(fn):
    """Run fn() with the process stderr (fd 2, where RDKit and the log write) sent to a file;
    return fn's result and the text written."""
    with tempfile.TemporaryFile() as f:
        sys.stderr.flush()
        saved = os.dup(2)
        os.dup2(f.fileno(), 2)
        try:
            out = fn()
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
        f.seek(0)
        return out, f.read().decode(errors="replace")


def _build():
    """Register the test models, start the API on a free port, and run every request once."""
    if "built" in _CACHE:
        return _CACHE["built"]
    tmp = Path(tempfile.mkdtemp())
    config = helpers.make_config(tmp)
    reg = Registry.from_config(config)

    # an RF with calibration + log10, a classifier, a broken artifact, a chemprop stand-in
    ids = dict(
        reg=helpers.register(reg, helpers.train_artifact(config, tmp, "reg", "regression", "H236",
                                                         calibration=CALIB, transform="log10"), features_type="H236"),
        clf=helpers.register(reg, helpers.train_artifact(config, tmp, "clf", "classification", "H236", seed=1),
                             features_type="H236", model_type="single_task_classification"),
        bad=helpers.register(reg, helpers.broken_artifact(tmp)),
        cp=helpers.register(reg, str(helpers.chemprop_dir(tmp, "cp", {"target_index": 1, "transform": "log10"})),
                            framework="chemprop", features_type="smiles", target_columns=["a", "b", "c"]),
    )
    config["api"] = {
        "max_batch": 8,
        "confidence_text": {"conf_recal": "recalibrated tree spread", "vote_margin": "vote margin"},
        "models": {
            "reg": {"name": "Reg", "unit": "uM", "value_id": ids["reg"], "confidence": "conf_recal"},
            "clf": {"name": "Clf", "unit": "", "value_id": ids["clf"], "confidence": "vote_margin",
                    "positive_class": "active"},
            "noconf": {"name": "No confidence", "unit": "uM", "value_id": ids["reg"]},
            "cp": {"name": "CP", "unit": "uM", "value_id": ids["cp"], "confidence_id": ids["reg"],
                   "confidence": "conf_recal"},
            "bad": {"name": "Broken", "unit": "", "value_id": ids["bad"]},
        },
    }

    # the server, with the chemprop worker mocked
    orig, ChempropWorker.call = ChempropWorker.call, helpers.fake_chemprop_call([])
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    post = lambda key, body: _request(port, f"/models/{key}/predict", body)
    public = [{"mol_id": f"p{i}", "mol_smi": s} for i, s in enumerate(PUBLIC)]
    try:
        r = dict(
            models=_request(port, "/models"), mixed=post("reg", MIXED), mixed_again=post("reg", MIXED),
            public=post("reg", public), clf=post("clf", MIXED), noconf=post("noconf", MIXED), cp=post("cp", MIXED),
            unknown=post("nope", MIXED), empty=post("reg", []), not_array=post("reg", {"mol_id": "x"}),
            int_id=post("reg", [{"mol_id": 5, "mol_smi": "CCO"}]), bad=post("bad", MIXED),
            too_many=post("reg", [{"mol_id": str(i), "mol_smi": "CCO"} for i in range(9)]),
        )

        # two requests at the same time
        both = {}
        threads = [threading.Thread(target=lambda k=k: both.__setitem__(k, post(k, MIXED))) for k in ("reg", "cp")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # what reaches stderr from descriptastorus, and during a request with bad SMILES
        def secret_request():
            logging.getLogger("descriptastorus").error("failed: %s", "CCO_DS_MARKER")
            return post("reg", SECRET)
        r["secret"], captured = _with_stderr(secret_request)
    finally:
        server.should_exit = True
        thread.join(timeout=30)
        ChempropWorker.call = orig

    # the shared MLTrail code, for parity: predict() + inverse transform, and conf_recal of the tree spread
    bundle = load_model("sklearn", reg.details(ids["reg"])["model_path"])
    feats = get_featurizer("H236", config)(pd.DataFrame({"compound": range(len(PUBLIC)), "smiles": PUBLIC}))
    _CACHE["built"] = dict(
        r=r, both=both, captured=captured, ids=ids,
        ref_value=inverse_transform(reg.predict(ids["reg"], pd.DataFrame({"smiles": PUBLIC}), smiles_column="smiles")["prediction"], "log10"),
        ref_conf=conf_recal(tree_std(bundle["model"], align_features(feats, bundle["feature_cols"])), CALIB),
    )
    return _CACHE["built"]


def _json(response):
    """The parsed body of a cached (status, text) response."""
    return json.loads(response[1])


class TestModels(unittest.TestCase):
    """GET /models."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()

    def test_lists_only_loaded_models(self):
        """The loaded entries are listed in config order; the broken one is left out."""
        # 200, and no `bad`
        self.assertEqual(self.b["r"]["models"][0], 200)
        self.assertEqual([m["key"] for m in _json(self.b["r"]["models"])], ["reg", "clf", "noconf", "cp"])

    def test_seven_keys(self):
        """Every entry has exactly the 7 keys of the contract."""
        keys = {"key", "name", "unit", "kind", "positive_class", "confidence", "version"}
        # no key missing, no key added
        self.assertTrue(all(set(m) == keys for m in _json(self.b["r"]["models"])))

    def test_kind_class_and_confidence(self):
        """kind follows model_type; positive_class only for a classifier; confidence is the method's sentence or null."""
        m = {e["key"]: e for e in _json(self.b["r"]["models"])}
        # regression: no positive class, the conf_recal sentence
        self.assertEqual((m["reg"]["kind"], m["reg"]["positive_class"], m["reg"]["confidence"]),
                         ("regression", None, "recalibrated tree spread"))
        # classification: the configured positive class, the vote_margin sentence
        self.assertEqual((m["clf"]["kind"], m["clf"]["positive_class"], m["clf"]["confidence"]),
                         ("classification", "active", "vote margin"))
        # no confidence method -> null
        self.assertIsNone(m["noconf"]["confidence"])

    def test_version_names_every_model(self):
        """version names the value model, then the confidence model when it differs."""
        m = {e["key"]: e for e in _json(self.b["r"]["models"])}
        cp, rf = self.b["ids"]["cp"], self.b["ids"]["reg"]
        # one model: "id<n> v1 (<date>)"
        self.assertRegex(m["reg"]["version"], rf"^id{rf} v1 \(\d{{8}}_\d{{6}}\)$")
        # two models joined by " + "
        self.assertRegex(m["cp"]["version"], rf"^id{cp} v1 \(\d{{8}}_\d{{6}}\) \+ id{rf} v1 \(\d{{8}}_\d{{6}}\)$")


class TestPredict(unittest.TestCase):
    """POST /models/{key}/predict."""

    @classmethod
    def setUpClass(cls):
        cls.b = _build()

    def test_mixed_batch(self):
        """Same length and order, every input key echoed unchanged, numbers on the valid rows, nulls on the bad ones."""
        status, out = self.b["r"]["mixed"][0], _json(self.b["r"]["mixed"])
        # 200, one object per input object, in order
        self.assertEqual((status, [o["mol_id"] for o in out]), (200, [m["mol_id"] for m in MIXED]))
        # every input key comes back unchanged (mol_smi not canonicalised, the extra key kept)
        self.assertTrue(all({k: o[k] for k in m} == m for m, o in zip(MIXED, out)))
        # exactly two keys added
        self.assertTrue(all(set(o) - set(m) == {"ppty_predicted", "ppty_confidence"} for m, o in zip(MIXED, out)))
        # valid rows are numbers; "not_a_smiles", "" and "   " are null on both keys
        self.assertEqual([o["ppty_predicted"] is None for o in out], [False, True, True, True, False])
        self.assertEqual([o["ppty_confidence"] is None for o in out], [False, True, True, True, False])

    def test_deterministic_and_valid_json(self):
        """The same request twice gives the same text, and the text holds no NaN or Infinity."""
        # byte-identical responses
        self.assertEqual(self.b["r"]["mixed"][1], self.b["r"]["mixed_again"][1])
        # only valid JSON numbers
        self.assertFalse(any(w in self.b["r"]["mixed"][1] for w in ("NaN", "Infinity")))

    def test_parity_with_mltrail(self):
        """ppty_predicted = inverse_transform(predict()) and ppty_confidence = conf_recal(tree_std), to < 1e-6."""
        out = _json(self.b["r"]["public"])
        # value: the raw-unit prediction of MLTrail's own predict()
        np.testing.assert_allclose([o["ppty_predicted"] for o in out], self.b["ref_value"], rtol=0, atol=1e-6)
        # confidence: the shared conf_recal of the same forest
        np.testing.assert_allclose([o["ppty_confidence"] for o in out], self.b["ref_conf"], rtol=0, atol=1e-6)

    def test_classification(self):
        """A classifier returns P(positive class) in [0, 1], and the confidence |2p - 1|."""
        out = [o for o in _json(self.b["r"]["clf"]) if o["ppty_predicted"] is not None]
        p = np.array([o["ppty_predicted"] for o in out])
        # probabilities
        self.assertTrue(((p >= 0) & (p <= 1)).all())
        # vote margin
        np.testing.assert_allclose([o["ppty_confidence"] for o in out], np.abs(2 * p - 1))

    def test_no_confidence_is_null_on_every_row(self):
        """A model with no confidence method returns ppty_confidence null on every row, never a constant."""
        out = _json(self.b["r"]["noconf"])
        # values still come back
        self.assertEqual(sum(o["ppty_predicted"] is not None for o in out), 2)
        # confidence always null
        self.assertTrue(all(o["ppty_confidence"] is None for o in out))

    def test_chemprop_value_and_rf_confidence(self):
        """chemprop: the target_index column in raw units (10 ** value); the confidence comes from the RF model."""
        out, rf = _json(self.b["r"]["cp"]), _json(self.b["r"]["mixed"])
        # the fake worker gives row i, task j = i + j; target_index 1, log10 -> 10 ** (i + 1)
        self.assertEqual([o["ppty_predicted"] for o in out], [10.0, None, None, None, 1e5])
        # the RF confidence of the same molecules
        self.assertEqual([o["ppty_confidence"] for o in out], [o["ppty_confidence"] for o in rf])

    def test_errors(self):
        """404 unknown key, 200 [] for [], 422 for a bad body or a numeric mol_id, 413 above max_batch, 503 not loaded."""
        r = self.b["r"]
        # unknown key, with the spec's detail
        self.assertEqual((r["unknown"][0], _json(r["unknown"])), (404, {"detail": "unknown model: nope"}))
        # an empty array
        self.assertEqual((r["empty"][0], _json(r["empty"])), (200, []))
        # not an array / mol_id not a string
        self.assertEqual((r["not_array"][0], r["int_id"][0]), (422, 422))
        # 9 molecules > max_batch 8
        self.assertEqual(r["too_many"][0], 413)
        # a model that did not load
        self.assertEqual(r["bad"][0], 503)
        self.assertTrue(_json(r["bad"])["detail"].startswith("model not loaded"))

    def test_concurrent_requests(self):
        """Two requests at the same time both come back correct (the same as when sent one by one)."""
        # each concurrent answer equals its sequential answer
        self.assertEqual(self.b["both"]["reg"], self.b["r"]["mixed"])
        self.assertEqual(self.b["both"]["cp"], self.b["r"]["cp"])

    def test_no_structure_in_log(self):
        """The log gets one line per request, with counts only: no SMILES, no mol_id, nothing from descriptastorus."""
        text = self.b["captured"]
        # the request was served
        self.assertEqual(self.b["r"]["secret"][0], 200)
        # no structure, no id, no descriptastorus message
        for s in [m["mol_smi"] for m in SECRET] + ["secret_id_7", "CCO_DS_MARKER"]:
            self.assertNotIn(s, text)
        # the request line: key, the model version that answered, molecules, nulls
        self.assertRegex(text, r"mltrail\.api reg id\d+v\d+ n=3 null=2")


if __name__ == "__main__":
    unittest.main()
