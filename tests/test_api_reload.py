"""Hot-reload tests for the ML_Hub_API: a newer model version swaps in without a restart.

Tiny models on public molecules (helpers); the chemprop worker is MOCKED. `_build` runs every
step ONCE and caches the result, so each test only asserts on that state and the assertions can
be tweaked without re-running.

Run from the repo root:
    python -m unittest discover -s tests
or:
    python tests/test_api_reload.py
"""
import json, os, socket, sys, tempfile, threading, time, unittest, urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # so `import helpers` resolves

import uvicorn

import helpers
from mltrail import Registry
from mltrail.api import Molecule, Service, create_app
from mltrail.backends import ChempropWorker

CALIB = {"rmse_cv": 0.5, "recal_a": -0.1, "recal_b": 0.8}
MOLS = [Molecule(mol_id="p1", mol_smi="CCO"), Molecule(mol_id="p2", mol_smi="c1ccccc1")]
_CACHE = {}


def _free_port():
    """A TCP port that is free on 127.0.0.1 now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _api(value_id, reload_seconds=0, **models):
    """An `api` config section: one `demo` key on value_id, plus any extra model entries."""
    return {"max_batch": 8, "reload_seconds": reload_seconds,
            "models": {"demo": {"name": "Demo", "unit": "u", "value_id": value_id,
                                "confidence": "conf_recal"}, **models}}


def _artifact(config, tmp, name, seed):
    """A tiny calibrated RF on public molecules, as a vault-ready artifact path."""
    return helpers.train_artifact(config, tmp, name, seed=seed, calibration=CALIB, transform="identity")


def _values(service, key="demo"):
    """The ppty_predicted list of one prediction call."""
    return [row["ppty_predicted"] for row in service.predict(key, MOLS)]


def _scenario_a():
    """One Service, reload_seconds off: refresh with no change, with a new version, with a broken
    one, and a chemprop model whose old checkpoint must be dropped."""
    tmp = Path(tempfile.mkdtemp())
    config = helpers.make_config(tmp)
    reg = Registry.from_config(config)
    mid = helpers.register(reg, _artifact(config, tmp, "v1", 0))
    cp = helpers.register(reg, str(helpers.chemprop_dir(tmp, "cp1", {"target_index": 0})),
                          framework="chemprop", features_type="smiles", target_columns=["a", "b", "c"])
    config["api"] = _api(mid, cp={"name": "CP", "unit": "u", "value_id": cp})

    requests = []
    saved, ChempropWorker.call = ChempropWorker.call, helpers.fake_chemprop_call(requests)
    try:
        service = Service(config)
        out = {"v1": _values(service), "quiet": service.refresh(), "stamp1": service.models["demo"]["stamp"]}

        # a newer version of the value model
        reg.add(model_id=mid, model=_artifact(config, tmp, "v2", 7), metrics={"r2": 0.5})
        out["swapped"] = service.refresh()
        out["v2"] = _values(service)
        out["stamp2"] = service.models["demo"]["stamp"]

        # a version that cannot load
        reg.add(model_id=mid, model=helpers.broken_artifact(tmp), metrics={"r2": 0.5})
        out["broken"] = service.refresh()
        out["after_broken"] = _values(service)
        out["errors"] = dict(service.errors)
        out["stamp3"] = service.models["demo"]["stamp"]

        # a newer chemprop checkpoint; the mocked call never starts a process, so stand one in
        out["cp_v1"] = service.models["cp"]["value"]["checkpoint"]
        service.worker.proc = True
        reg.add(model_id=cp, model=str(helpers.chemprop_dir(tmp, "cp2", {"target_index": 0})),
                metrics={"r2": 0.5})
        out["cp_swapped"] = service.refresh()
        out["cp_v2"] = service.models["cp"]["value"]["checkpoint"]
        out["worker_requests"] = [r for r in requests if r.get("op") == "drop"]
        service.worker.proc = None
        service.close()
    finally:
        ChempropWorker.call = saved
    return out


def _scenario_b():
    """A Service with the watcher on: a new version must swap in with no call to refresh."""
    tmp = Path(tempfile.mkdtemp())
    config = helpers.make_config(tmp)
    reg = Registry.from_config(config)
    mid = helpers.register(reg, _artifact(config, tmp, "v1", 0))
    config["api"] = _api(mid, reload_seconds=0.2)

    service = Service(config)
    service.start()
    reg.add(model_id=mid, model=_artifact(config, tmp, "v2", 7), metrics={"r2": 0.5})
    deadline = time.time() + 20
    while service.models["demo"]["stamp"][0][1] == 1 and time.time() < deadline:
        time.sleep(0.1)
    out = {"stamp": service.models["demo"]["stamp"], "alive": service.thread.is_alive()}
    service.close()
    out["thread_after_close"] = service.thread
    return out


def _scenario_c():
    """The running app: POST /reload after a new version is registered."""
    tmp = Path(tempfile.mkdtemp())
    config = helpers.make_config(tmp)
    reg = Registry.from_config(config)
    mid = helpers.register(reg, _artifact(config, tmp, "v1", 0))
    config["api"] = _api(mid)

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(config), host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    def post(path):
        req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=b"",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)

    try:
        out = {"quiet": post("/reload")}
        reg.add(model_id=mid, model=_artifact(config, tmp, "v2", 7), metrics={"r2": 0.5})
        out["pushed"] = post("/reload")
    finally:
        server.should_exit = True
        thread.join(timeout=60)
    return out


def _build():
    """Run the three scenarios once and cache them."""
    if "built" not in _CACHE:
        _CACHE["built"] = {"a": _scenario_a(), "b": _scenario_b(), "c": _scenario_c()}
    return _CACHE["built"]


class ReloadTests(unittest.TestCase):
    """Reload on a version change, keep the old model on a failure, and free the old checkpoint."""

    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.c = (_build()[k] for k in "abc")

    def test_refresh_without_a_registry_change_does_nothing(self):
        """Input: refresh() right after the service loaded. Expect: no key reloaded, because the
        registry file did not move — the check costs one stat."""
        # nothing was registered between the two calls
        self.assertEqual(self.a["quiet"], [])
        # the loaded entry is still version 1
        self.assertEqual(self.a["stamp1"][0][1], 1)

    def test_a_newer_version_swaps_in(self):
        """Input: a second version of the value model, then refresh(). Expect: the key is
        reloaded, its stamp says v2, and the predictions come from the new forest."""
        # refresh names the key it loaded
        self.assertEqual(self.a["swapped"], ["demo"])
        # the stamp follows the registry's latest version
        self.assertEqual(self.a["stamp2"][0][1], 2)
        # the new forest was trained on other labels, so the numbers move
        self.assertNotEqual(self.a["v1"], self.a["v2"])

    def test_a_version_that_cannot_load_keeps_the_running_model(self):
        """Input: a third version whose artifact is not a joblib file. Expect: no key reloaded,
        the reason in `errors`, the v2 entry still loaded, and predictions unchanged."""
        # the broken version is not swapped in
        self.assertEqual(self.a["broken"], [])
        # the failure is recorded with its exception type
        self.assertIn("demo", self.a["errors"])
        # the entry still holds version 2
        self.assertEqual(self.a["stamp3"][0][1], 2)
        # the service keeps answering with the model it had
        self.assertEqual(self.a["after_broken"], self.a["v2"])

    def test_the_old_chemprop_checkpoint_is_dropped(self):
        """Input: a second version of a chemprop model. Expect: the entry points at the new
        checkpoint, and the worker is told to free the old one, so it holds one copy."""
        # the chemprop key reloaded onto the new vault directory
        self.assertEqual(self.a["cp_swapped"], ["cp"])
        self.assertNotEqual(self.a["cp_v1"], self.a["cp_v2"])
        # the worker received exactly one drop, naming the checkpoint that left
        self.assertEqual(self.a["worker_requests"], [{"op": "drop", "path": str(self.a["cp_v1"])}])

    def test_the_watcher_thread_loads_a_new_version_on_its_own(self):
        """Input: a Service with api.reload_seconds set, and a new version registered after it
        started. Expect: the stamp moves to v2 with no refresh() call, and close() ends the
        thread."""
        # the watcher saw the registry change by itself
        self.assertEqual(self.b["stamp"][0][1], 2)
        # it was still running when the version arrived
        self.assertTrue(self.b["alive"])
        # close() joined it
        self.assertIsNone(self.b["thread_after_close"])

    def test_the_reload_endpoint_answers_the_keys_and_versions(self):
        """Input: POST /reload before and after a new version. Expect: an empty `reloaded` list
        first, then the key, and `versions` naming the id and version that now answer."""
        # nothing changed, so nothing reloaded
        self.assertEqual(self.c["quiet"]["reloaded"], [])
        # the push names the key it loaded
        self.assertEqual(self.c["pushed"]["reloaded"], ["demo"])
        # the answer reports the version that serves now
        self.assertIn("v2", self.c["pushed"]["versions"]["demo"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
