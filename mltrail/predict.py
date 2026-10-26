"""Prediction orchestration: read dataset -> featurize -> load model -> align -> predict.

Output columns: smiles, compound, then prediction column(s) (+ probability for
classification). Rows whose SMILES fail to parse get null predictions.

`predict` is two halves that other code can call on their own: `load_predictor` loads a model
once, and `predict_frame` predicts any number of frames with it (the API works this way).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backends import ChempropWorker, align_features, load_model, resolve_checkpoint
from .featurizers import get_featurizer
from .readers import read_dataset
from .schema import is_generative


def predict(registry, model_id, dataset, smiles_column=None, compound_id=None,
            pred_output=None, model_path=None, config=None):
    """Predict properties for a dataset using a registered model; returns a DataFrame.

    `dataset` is a file path (csv/tsv/excel/sdf) or an in-memory pandas DataFrame. Reads it,
    featurizes per the model's features_type, aligns feature columns to those the model was
    trained on, predicts, and (if `pred_output` given) writes a CSV. `model_path` overrides the
    registered path (for folder-style artifacts). A chemprop model runs in a worker process that
    stops at the end of the call. Raises ValueError for generative models, which MLTrail stores
    as metadata only.
    """
    entry = registry.details(model_id)
    if is_generative(entry["model_type"]):
        raise ValueError(
            f"model {model_id} is generative ({entry['model_type']}); MLTrail stores its "
            "metadata only — predict/generate is not possible."
        )

    df = read_dataset(dataset, smiles_column, compound_id).reset_index(drop=True)
    df["_key"] = np.arange(len(df))

    with ChempropWorker(config or {}) as worker:
        preds = predict_frame(load_predictor(entry, config or {}, model_path, worker), df)

    out = df.merge(preds, on="_key", how="left").drop(columns="_key")
    prediction_cols = [c for c in out.columns if c not in ("smiles", "compound")]
    out = out[["smiles", "compound", *prediction_cols]]
    if pred_output:
        out.to_csv(pred_output, index=False)
    return out


def load_predictor(entry, config, model_path=None, worker=None):
    """Load a registered model once, for any number of `predict_frame` calls.

    `entry` is ``registry.details(id)``. Returns a dict with the `entry` and its `featurize`
    callable (None for a SMILES-only chemprop model), plus either the loaded bundle (`model`,
    `feature_cols` and extras such as `calibration`, `transform`) or, for chemprop, the `worker`
    that holds the `checkpoint`, the output `columns` (named by the entry's `target_columns` when
    the count matches) and the keys of its ``deploy_meta.json`` (e.g. `descriptor_cols`,
    `target_index`, `transform`). A chemprop model needs a `ChempropWorker`.
    """
    path = model_path or entry["model_path"]
    featurize = None if entry["features_type"] == "smiles" else get_featurizer(entry["features_type"], config)
    if entry["framework"] != "chemprop":
        return {**load_model(entry["framework"], path), "entry": entry, "featurize": featurize}

    # chemprop: the checkpoint goes into the worker
    meta_path = Path(path) / "deploy_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}   #_> dict={endpoint,tasks,target_index,descriptor_cols,transform,...}
    checkpoint = resolve_checkpoint(path)
    columns, targets = worker.load(checkpoint), entry.get("target_columns")

    return {**meta, "entry": entry, "featurize": featurize, "worker": worker, "checkpoint": checkpoint,
            "columns": list(targets) if targets and len(targets) == len(columns) else columns}


def predict_frame(predictor, df, feats=None):
    """Predict df[_key, smiles] with a loaded predictor; return df[_key, <prediction columns>].

    `feats` is ``predictor['featurize']`` applied to df (keyed by compound = _key): pass it to
    featurize once for several models, or leave it None to featurize here. A row that does not
    featurize, or that chemprop cannot read, is left out, so a left merge on `_key` gives it
    nulls. When no row is left, only `_key` comes back.
    """
    if feats is None and predictor["featurize"] is not None:
        feats = predictor["featurize"](pd.DataFrame({"compound": df["_key"].values, "smiles": df["smiles"].values}))
    if "worker" in predictor:
        return _chemprop_frame(predictor, df, feats)
    if len(feats) == 0:
        return pd.DataFrame({"_key": []})

    X = align_features(feats, predictor["feature_cols"])
    preds = _format_predictions(predictor["entry"]["model_type"], predictor["model"], X)
    preds.insert(0, "_key", feats["compound"].values)
    return preds


def _chemprop_frame(predictor, df, feats):
    """chemprop predictions keyed by _key: each SMILES, plus its `descriptor_cols` from feats, goes to the worker."""
    rows = df if feats is None else df.set_index("_key").loc[feats["compound"]].reset_index()
    dcols = predictor.get("descriptor_cols") or []
    preds = predictor["worker"].predict(predictor["checkpoint"], rows["smiles"], feats[dcols].to_numpy() if dcols else None)

    keep = [i for i, p in enumerate(preds) if p is not None]
    out = pd.DataFrame([preds[i] for i in keep], columns=predictor["columns"])
    out.insert(0, "_key", rows["_key"].to_numpy()[keep])
    return out


def _format_predictions(model_type, model, X):
    """Build a DataFrame of prediction column(s) for the valid rows, shaped by model_type."""
    result = pd.DataFrame(index=range(len(X)))
    if model_type == "single_task_classification":
        result["prediction"] = model.predict(X)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X)
            result["probability"] = proba[:, 1] if proba.shape[1] == 2 else proba.max(axis=1)
    elif model_type in ("multitask_regression", "multitask_classification"):
        preds = np.asarray(model.predict(X))
        preds = preds[:, None] if preds.ndim == 1 else preds
        for j in range(preds.shape[1]):
            result[f"pred_{j}"] = preds[:, j]
    else:  # single_task_regression and any other single-output model
        result["prediction"] = model.predict(X)
    return result.reset_index(drop=True)
