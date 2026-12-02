"""ML_Hub_API: serve MLTrail models as a small JSON API to other services on this machine.

    GET  /models               -> one object per served model: key, name, unit, kind,
                                  positive_class, confidence, version
    POST /models/{key}/predict -> the request array (objects with string mol_id, mol_smi), each
                                  object plus ppty_predicted and ppty_confidence, in the same order
    POST /reload               -> load any newer model version now; answer the keys loaded

Config `api.models` lists the served models: a value model (`value_id`, gives ppty_predicted in
raw units) and the model + method of the confidence (`confidence_id`, `confidence`). The lifespan
handler loads every model once; a model that fails to load is left out of /models and answers
503. A lock serialises the predictions. No structure reaches the log.

The registry says which version each id serves, so a retrain changes it. `api.reload_seconds`
(0 = off) makes a daemon thread watch the registry file and load a newer version outside the
lock, then swap it in; no request waits for the load. A new KEY still needs the config and a
restart. Run it with one worker:

    OMP_NUM_THREADS=64 uvicorn mltrail.api:app --host 127.0.0.1 --port 8060 --workers 1
"""
import logging
import math
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict
from rdkit import RDLogger

from .backends import ChempropWorker, align_features
from .config import default_config
from .postprocess import (conf_dist, conf_recal, inverse_transform, morgan_bits,
                          nn_tanimoto_dist, tree_std, vote_margin)
from .predict import load_predictor, predict_frame
from .registry import Registry

CONFIDENCE_METHODS = (None, "conf_recal", "conf_dist", "vote_margin")

# mute the RDKit and descriptastorus logs
RDLogger.DisableLog("rdApp.*")
logging.getLogger("descriptastorus").setLevel(logging.CRITICAL + 1)

# one log line per request: model key, molecules, nulls, seconds
log = logging.getLogger("mltrail.api")
log.setLevel(logging.INFO)
log.propagate = False
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(levelname)s: mltrail.api %(message)s"))
log.addHandler(handler)


class Molecule(BaseModel):
    """One request object: string `mol_id` and `mol_smi`; any other key is kept and echoed."""

    model_config = ConfigDict(extra="allow")
    mol_id: str
    mol_smi: str


def number(x):
    """A JSON number, or None for NaN and ±inf."""
    return float(x) if math.isfinite(x) else None


def entry_ids(spec):
    """The model ids one `api.models` entry needs: the value model, then the confidence model."""
    return list(dict.fromkeys([spec["value_id"], spec.get("confidence_id", spec["value_id"])]))


def entry_stamp(spec, registry):
    """The (id, version) pairs an entry serves right now — what a reload compares."""
    return tuple((i, registry.details(i)["version"]) for i in entry_ids(spec))


def stamp_text(stamp):
    """A stamp as one log word: id32v2+id20v2."""
    return "+".join(f"id{i}v{v}" for i, v in stamp)


def checkpoints(entry):
    """The chemprop checkpoints a loaded entry holds; empty for a sklearn entry."""
    return {p["checkpoint"] for p in (entry["value"], entry["conf"]) if "checkpoint" in p}


def confidence_text(config, method, conf):
    """The GET /models sentence of the method actually served, with <terms> filled in for conf_dist."""
    text = (config["api"].get("confidence_text") or {}).get(method) if method else None
    if text and method == "conf_dist":
        text = text.replace("<terms>", " + ".join(conf["calibration"]["conf_terms"]))
    return text


def reference_bits(registry, entry, bundle, key):
    """Morgan bits of the compounds each distance term of `bundle` measures against.

    The bundle names them (`ref_ids`); the vault holds their SMILES in the archived training set.
    Returns {} when the bundle carries no distance calibration, or when a block cannot be rebuilt
    in full — the caller then serves conf_recal instead. A SHORTER reference block would shift every
    distance away from the plane the calibration was fitted on, and the confidence would be wrong
    without saying so.
    """
    calibration = (bundle or {}).get("calibration") or {}
    if not calibration.get("conf_terms"):
        return {}
    try:
        archive = registry.load_training_set(int(entry["id"]))
        column = "compound_id" if "compound_id" in archive else "compound"
        smiles = archive.set_index(column)["smiles"]
        smiles = smiles[~smiles.index.duplicated()]
    except Exception as ex:
        log.warning("%s: training set unavailable (%s); serving conf_recal", key, ex)
        return {}

    out = {}
    for term in calibration["conf_terms"]:
        wanted = (bundle.get("ref_ids") or {}).get(term) or []
        have = [i for i in wanted if i in smiles.index]
        if not have or len(have) < len(wanted):
            log.warning("%s: %s reference block incomplete in the vault (%d of %d); serving conf_recal",
                        key, term, len(have), len(wanted))
            return {}
        out[term] = morgan_bits(smiles.loc[have].tolist())
    return out


def load_entry(key, spec, registry, config, worker):
    """Load the models of one `api.models` entry once; return them with its GET /models object."""
    ids = entry_ids(spec)
    entries = [registry.details(i) for i in ids]
    value = load_predictor(entries[0], config, worker=worker)
    conf = load_predictor(entries[1], config, worker=worker) if len(ids) == 2 else value
    kind = "classification" if entries[0]["model_type"].endswith("classification") else "regression"
    method = spec.get("confidence")

    # which output column is the value, and its transform
    if kind == "classification":
        column, transform = "probability", None
    elif "worker" in value:
        column, transform = value["columns"][value.get("target_index", 0)], value.get("transform", "identity")
    else:
        column, transform = "prediction", value.get("transform", "identity")

    # the confidence method must fit its model
    if method not in CONFIDENCE_METHODS:
        raise ValueError(f"unknown confidence method {method!r}; use one of {CONFIDENCE_METHODS}")
    if method in ("conf_recal", "conf_dist") and not (conf.get("calibration")
                                                      and hasattr(conf.get("model"), "estimators_")):
        raise ValueError(f"{method} needs a forest with a calibration; model {ids[-1]} has none")

    # conf_dist also needs the distance calibration AND its reference blocks; without either, the
    # entry degrades to conf_recal, which every RF bundle can serve. GET /models then reports the
    # sentence actually served, never the one the config asked for.
    bits = reference_bits(registry, entries[-1], conf, key) if method == "conf_dist" else {}
    if method == "conf_dist" and not bits:
        log.warning("%s: no usable distance calibration on model %s; serving conf_recal", key, ids[-1])
        method = "conf_recal"
    if method == "conf_dist":
        log.info("%s: conf_dist = uq_std + %s (%s)", key, " + ".join(conf["calibration"]["conf_terms"]),
                 ", ".join(f"{t} ref {len(b)}" for t, b in bits.items()))
    if method == "vote_margin" and (kind != "classification" or conf is not value):
        raise ValueError("vote_margin needs a classifier that is also the value model")

    info = {"key": key, "name": spec["name"], "unit": spec.get("unit", ""), "kind": kind,
            "positive_class": spec.get("positive_class") if kind == "classification" else None,
            "confidence": confidence_text(config, method, conf),
            "version": " + ".join(f"id{e['id']} v{e['version']} ({e['date']})" for e in entries)}
    return {"info": info, "value": value, "conf": conf, "method": method, "column": column,
            "transform": transform, "ref_bits": bits,
            "stamp": tuple((e["id"], e["version"]) for e in entries)}


def values(m, df, feats):
    """ppty_predicted for df[_key, smiles] in df order: the value column in raw units (NaN = null)."""
    preds = predict_frame(m["value"], df, feats).reindex(columns=["_key", m["column"]])
    v = df[["_key"]].merge(preds, on="_key", how="left")[m["column"]].to_numpy(float)
    return inverse_transform(v, m["transform"]) if m["transform"] else v


def confidences(m, df, feats, value):
    """ppty_confidence for df[_key, smiles] in df order; null wherever the value is null."""
    if m["method"] in ("conf_recal", "conf_dist"):
        c = m["conf"]
        cfeats = feats if c["featurize"] is m["value"]["featurize"] else c["featurize"](
            pd.DataFrame({"compound": df["_key"], "smiles": df["smiles"]}))
        X = align_features(cfeats, c["feature_cols"])
        if not len(X):
            scores = []
        elif m["method"] == "conf_dist":
            # the F* block of the featurized frame IS the Morgan fingerprint the terms measure with
            qbits = cfeats[[col for col in cfeats.columns if col.startswith("F")]].to_numpy(np.uint8)
            scores = conf_dist(tree_std(c["model"], X),
                               {t: nn_tanimoto_dist(qbits, b) for t, b in m["ref_bits"].items()},
                               c["calibration"])
        else:
            scores = conf_recal(tree_std(c["model"], X), c["calibration"])
        spread = pd.DataFrame({"_key": cfeats["compound"].to_numpy(), "conf": scores})
        conf = df[["_key"]].merge(spread, on="_key", how="left")["conf"].to_numpy(float)
    elif m["method"] == "vote_margin":
        conf = vote_margin(value)
    else:
        conf = np.full(len(df), np.nan)
    return np.where(np.isnan(value), np.nan, conf)


def score(m, smiles):
    """ppty_predicted and ppty_confidence for a list of SMILES, featurized once, in input order."""
    df = pd.DataFrame({"_key": np.arange(len(smiles)), "smiles": smiles})
    feats = None if m["value"]["featurize"] is None else m["value"]["featurize"](
        pd.DataFrame({"compound": df["_key"], "smiles": df["smiles"]}))
    value = values(m, df, feats)
    return value, confidences(m, df, feats, value)


class Service:
    """The served models, each loaded once, and the lock that serialises the predictions.

    `refresh` loads an entry again when the registry gives one of its ids a newer version. It
    loads outside the lock and then swaps the loaded dict, so no request waits for a load, and a
    request that is running finishes on the model it started with.
    """

    def __init__(self, config):
        api = config.get("api") or {}
        self.config, self.specs = config, api.get("models") or {}
        self.max_batch = api.get("max_batch", 1000)
        self.reload_seconds = api.get("reload_seconds", 0)
        self.registry_path = Path(config["registry_path"])
        self.worker = ChempropWorker(config)
        self.lock, self.reload_lock, self.stop = threading.Lock(), threading.Lock(), threading.Event()
        self.thread, self.mark = None, None
        self.models, self.errors = {}, {}
        self.refresh(force=True)
        log.info("serving %d models: %s", len(self.models), ", ".join(self.models))

    def _mark(self):
        """(mtime_ns, size) of the registry file, or None when it is missing."""
        try:
            stat = self.registry_path.stat()
        except OSError:
            return None
        return stat.st_mtime_ns, stat.st_size

    def refresh(self, force=False):
        """Load every entry whose (id, version) changed; return the keys loaded.

        The registry file is read only when its mtime or its size moved, so the check costs a
        stat. A load that fails leaves the running model in place and its reason in `errors`.
        """
        with self.reload_lock:
            mark = self._mark()
            if not force and mark == self.mark:
                return []
            registry = Registry.from_config(self.config)
            models, errors, done = dict(self.models), dict(self.errors), []
            for key, spec in self.specs.items():
                try:
                    if key in models and models[key]["stamp"] == entry_stamp(spec, registry):
                        continue
                    entry = load_entry(key, spec, registry, self.config, self.worker)
                except Exception as e:
                    errors[key] = f"{type(e).__name__}: {e}"
                    log.warning("%s not loaded: %s", key, errors[key])
                    continue
                models[key], _ = entry, errors.pop(key, None)
                done.append(key)

            # swap the whole dict, so a reader never sees it change under itself
            live = set().union(*(checkpoints(e) for e in self.models.values()))
            with self.lock:
                self.models, self.errors, self.mark = models, errors, mark
            for path in live - set().union(*(checkpoints(e) for e in models.values())):
                self.worker.drop(path)
            if done:
                log.info("loaded %s", ", ".join(f"{k} {stamp_text(models[k]['stamp'])}" for k in done))
            return done

    def start(self):
        """Start the registry watcher, when `api.reload_seconds` asks for one."""
        if self.reload_seconds and self.thread is None:
            self.thread = threading.Thread(target=self._watch, name="mltrail-reload", daemon=True)
            self.thread.start()
            log.info("watching %s every %s s", self.registry_path, self.reload_seconds)

    def _watch(self):
        """Call refresh every `reload_seconds` until close() sets the stop event."""
        while not self.stop.wait(self.reload_seconds):
            try:
                self.refresh()
            except Exception as e:
                log.warning("reload failed: %s: %s", type(e).__name__, e)

    def close(self):
        """Stop the watcher, then the chemprop worker."""
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=30)
            self.thread = None
        self.worker.close()

    def predict(self, key, mols):
        """The request objects, each plus ppty_predicted and ppty_confidence, in order."""
        model = self.models.get(key)
        if model is None and key in self.errors:
            raise HTTPException(503, f"model not loaded: {self.errors[key]}")
        if model is None:
            raise HTTPException(404, f"unknown model: {key}")
        if len(mols) > self.max_batch:
            raise HTTPException(413, f"too many molecules: {len(mols)} > {self.max_batch}")
        if not mols:
            return []

        t = time.time()
        try:
            with self.lock:
                value, conf = score(model, [m.mol_smi for m in mols])
        except Exception as e:
            log.error("%s n=%d failed: %s", key, len(mols), type(e).__name__)
            raise HTTPException(500, f"prediction failed: {type(e).__name__}: {e}")
        log.info("%s %s n=%d null=%d %.1fs", key, stamp_text(model["stamp"]), len(mols),
                 int(np.isnan(value).sum()), time.time() - t)
        return [{**m.model_dump(), "ppty_predicted": number(v), "ppty_confidence": number(c)}
                for m, v, c in zip(mols, value, conf)]


def create_app(config=None):
    """The FastAPI app; its lifespan loads every model of `api.models` once (default: MLTrail's own config)."""

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = Service(config or default_config())
        app.state.service.start()
        yield
        app.state.service.close()

    app = FastAPI(title="ML_Hub_API", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/models")
    def models():
        """The served models; answers from memory, so it never waits for a prediction."""
        return [m["info"] for m in app.state.service.models.values()]

    @app.post("/reload")
    def reload():
        """Load any newer model version now; answer the keys loaded and every key's version."""
        done = app.state.service.refresh(force=True)
        return {"reloaded": done,
                "versions": {k: m["info"]["version"] for k, m in app.state.service.models.items()}}

    @app.post("/models/{key}/predict")
    def predict(key: str, mols: list[Molecule]):
        """The request array, each object plus ppty_predicted and ppty_confidence."""
        return app.state.service.predict(key, mols)

    return app


app = create_app()
