"""Turn model outputs into served values: raw units, and a confidence in [0, 1].

Shared by the API and by any app that shows MLTrail predictions (e.g. the ADME webapp), so the
numbers cannot drift between them. A model bundle or a chemprop ``deploy_meta.json`` names its
own `transform`; an RF bundle carries its `calibration`.
"""
import numpy as np

# modelling space -> raw units, keyed by a model's `transform`
INVERSE = {
    "log10": lambda a: np.power(10.0, a),
    "identity": lambda a: a,
    "logit_pct": lambda a: 100.0 / (1.0 + np.power(10.0, -a)),
}


def inverse_transform(values, transform):
    """Modelling-space values -> raw units, for a model's `transform` (log10 | identity | logit_pct)."""
    return INVERSE[transform](np.asarray(values, dtype=float))


def tree_std(model, X):
    """Spread of a forest: the std (ddof 0) of its per-tree predictions, one value per row of X."""
    X = np.asarray(X)
    return np.stack([t.predict(X) for t in model.estimators_]).std(axis=0)


def conf_recal(std, calibration):
    """Confidence in (0, 1] from the tree spread: exp(-clip(recal_a + recal_b * std, 0) / rmse_cv).

    `calibration` is the RF bundle's dict: `rmse_cv` and the `recal_a`, `recal_b` line fitted on
    the CV residuals.
    """
    resid = np.clip(calibration.get("recal_a", 0.0) + calibration.get("recal_b", 0.0) * np.asarray(std), 0.0, None)
    return np.exp(-resid / calibration["rmse_cv"])


def vote_margin(p):
    """Confidence of a binary classifier: |2p - 1|, so 0 at p = 0.5 and 1 when every tree agrees."""
    return np.abs(2.0 * np.asarray(p, dtype=float) - 1.0)
