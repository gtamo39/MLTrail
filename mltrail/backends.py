"""Model backends: load/save an artifact and expose its features, dispatched by framework.

sklearn is fully supported, including the ``{'model', 'feature_cols', ...}`` dict format
used by the H236 production models. chemprop models are stored as a checkpoint directory and
predicted by a worker process in the chemprop env (chemprop is not a dependency of MLTrail's own
env) — see ``ChempropWorker``. Generative models never reach a backend — blocked in `predict`.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np

# Frameworks whose artifacts are joblib-serialized estimators (optionally wrapped in a dict).
JOBLIB_FRAMEWORKS = {"sklearn", "xgboost", "lightgbm"}

# chemprop checkpoint patterns, most-preferred first (the exported `best.pt` over raw lightning ckpts).
CHEMPROP_CKPT_GLOBS = ("**/best*.pt", "**/*.pt", "**/best*.ckpt", "**/*.ckpt")

# the script ChempropWorker runs with the chemprop env's python
CHEMPROP_WORKER = Path(__file__).with_name("chemprop_worker.py")


def save_model(model, dest_dir, model_id, version):
    """Materialize a model artifact into the vault as ``<id>_v<version>`` and return its path.

    `model` is either a filesystem path (an existing artifact copied verbatim — a file keeps
    its extension, a directory is copytree'd) or an in-memory object (joblib.dump'ed to
    ``<id>_v<version>.joblib``). `dest_dir` is created if absent.
    """
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{model_id}_v{version}"
    if isinstance(model, (str, Path)):
        src = Path(model)
        if not src.exists():
            raise FileNotFoundError(f"model artifact not found: {src}")
        if src.is_dir():
            dest = dest_dir / stem
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest)
        else:
            dest = dest_dir / f"{stem}{src.suffix}"
            shutil.copy2(src, dest)
    else:
        dest = dest_dir / f"{stem}.joblib"
        joblib.dump(model, dest)
    return str(dest)


def load_model(framework, model_path):
    """Load a model artifact into a dict: `model`, `feature_cols` and the bundle's other keys.

    A ``{'model', 'feature_cols', ...}`` bundle keeps every key (e.g. `calibration`, `transform`);
    a bare estimator gets ``feature_cols=None``. A forest is set to ``n_jobs=1``, so it adds its
    trees in one fixed order and a repeat call gives the same bits. chemprop models are not
    loaded here: `ChempropWorker` loads them in the chemprop env.
    """
    if framework in JOBLIB_FRAMEWORKS:
        obj = joblib.load(model_path)
        bundle = dict(obj) if isinstance(obj, dict) and "model" in obj else {"model": obj}
        bundle.setdefault("feature_cols", None)

        # add the trees in a fixed order
        if hasattr(bundle["model"], "estimators_") and hasattr(bundle["model"], "n_jobs"):
            bundle["model"].n_jobs = 1
        return bundle
    if framework == "chemprop":
        raise NotImplementedError("chemprop models are loaded by ChempropWorker, not load_model")
    raise ValueError(f"unknown framework {framework!r}")


def resolve_checkpoint(model_path):
    """Resolve a chemprop checkpoint file from a registered model_path.

    Accepts a checkpoint file directly, or a chemprop model directory (as saved by the training
    run) under which the exported ``best*.pt`` is preferred over raw lightning ``*.ckpt``.
    """
    p = Path(model_path)
    if p.is_file():
        return p
    for pattern in CHEMPROP_CKPT_GLOBS:
        hits = sorted(p.glob(pattern), key=lambda f: f.stat().st_mtime)
        if hits:
            return hits[-1]
    raise FileNotFoundError(f"no chemprop checkpoint (.pt/.ckpt) found under {p}")


class ChempropWorker:
    """A process in the chemprop env that loads each checkpoint once and predicts on request.

    It runs ``chemprop_worker.py`` with ``config['chemprop']['python']`` (default: this
    interpreter) and ``batch_size`` (default 64, the chemprop CLI default), and talks one JSON
    line per request over stdin/stdout. The process starts on the first `load` and stops on
    `close`, or at the end of a ``with`` block. Not thread-safe: the caller serialises calls.
    A failure raises RuntimeError, and its message never holds a SMILES.
    """

    def __init__(self, config):
        self.cfg = config.get("chemprop") or {}
        self.proc = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def call(self, request):
        """Send one request to the worker (started on first use) and return its reply dict."""
        if self.proc is None:
            cmd = [self.cfg.get("python") or sys.executable, str(CHEMPROP_WORKER),
                   str(self.cfg.get("batch_size", 64))]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.DEVNULL, text=True)
        try:
            self.proc.stdin.write(json.dumps(request) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except BrokenPipeError:
            line = ""
        if not line:
            raise RuntimeError(f"chemprop worker stopped (exit code {self.proc.poll()}); "
                               "check `chemprop.python` in the config")
        reply = json.loads(line)
        if "error" in reply:
            raise RuntimeError(f"chemprop worker: {reply['error']}")
        return reply

    def drop(self, checkpoint):
        """Free the worker's copy of a checkpoint. Does nothing while no worker runs."""
        if self.proc is not None:
            self.call({"op": "drop", "path": str(checkpoint)})

    def load(self, checkpoint):
        """Load a checkpoint file once; return the model's output column names."""
        return self.call({"op": "load", "path": str(checkpoint)})["columns"]

    def predict(self, checkpoint, smiles, x_d=None):
        """Predict with a loaded checkpoint.

        `x_d` holds one row of extra descriptors per SMILES (None for a SMILES-only model).
        Returns one list of task values per SMILES, or None where chemprop cannot read it.
        """
        return self.call({"op": "predict", "path": str(checkpoint), "smiles": [str(s) for s in smiles],
                          "x_d": None if x_d is None else np.asarray(x_d, dtype=float).tolist()})["preds"]

    def close(self):
        """Stop the process: it exits at the end of its input."""
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait(timeout=60)
            self.proc.stdout.close()
            self.proc = None


def align_features(feat_df, feature_cols):
    """Drop 'compound' and, if feature_cols is given, select/reorder to the trained columns.

    Missing columns are filled with 0 (absent fingerprint bits); output is float32 to match
    how the production models were trained.
    """
    X = feat_df.drop(columns=["compound"], errors="ignore")
    if feature_cols is not None:
        X = X.reindex(columns=feature_cols, fill_value=0)
    return X.astype("float32")
