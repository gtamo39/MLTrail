"""Turn model outputs into served values: raw units, and a confidence in [0, 1].

Shared by the API and by any app that shows MLTrail predictions (e.g. the ADME webapp), so the
numbers cannot drift between them. A model bundle or a chemprop ``deploy_meta.json`` names its
own `transform`; an RF bundle carries its `calibration`.
"""
import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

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


def morgan_bits(smiles, n_bits=2048, radius=2):
    """Morgan bits that reproduce the `F*` columns of the H236/H237 featurizers.

    radius 2, 2048 bits, chirality included — the same generator `featurizers.h236` uses, so a
    distance measured here is measured in the space the model trained in. An unparseable SMILES
    gives an all-zero row, which sits at distance 1.0 from everything.

    :param iterable smiles: SMILES strings
    :param int n_bits: fingerprint length, matching the F column count
    :param int radius: Morgan radius
    :return array: (n, n_bits) uint8 fingerprint matrix
    """
    smiles = list(smiles)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits, includeChirality=True)
    bits = np.zeros((len(smiles), n_bits), np.uint8)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) and smi else None
        if mol is not None:
            DataStructs.ConvertToNumpyArray(gen.GetFingerprint(mol), bits[i])
    return bits


def nn_tanimoto_dist(query_bits, ref_bits):
    """Nearest-neighbour Tanimoto distance of every query row to the reference rows.

    0 means the reference set holds an identical fingerprint; 1 means no bit is shared with any
    of them.

    :param array query_bits: (n_query, n_bits) binary fingerprint matrix
    :param array ref_bits: (n_ref, n_bits) binary fingerprint matrix
    :return array: (n_query,) nearest-neighbour distance
    """
    a, b = np.asarray(query_bits, np.float32), np.asarray(ref_bits, np.float32)
    inter = a @ b.T
    return 1.0 - (inter / (a.sum(1)[:, None] + b.sum(1)[None, :] - inter + 1e-9)).max(1)


def conf_dist(std, dists, calibration):
    """Confidence in (0, 1] from the tree spread AND the distance to the model's reference blocks.

    exp(-clip(a + b*std + one coefficient per distance term, 0) / rmse_cv). The tree spread says
    how much the forest disagrees with itself; it does not say whether the molecule looks like
    anything the forest saw. `calibration` carries `conf_terms` (the term names, in coefficient
    order), `conf_coefs` (intercept, std, then one per term) and `rmse_cv`.

    :param array std: the per-row tree spread
    :param dict dists: term name -> (n,) distance array; must hold every name in conf_terms
    :param dict calibration: the RF bundle's calibration
    :return array: confidence per row
    """
    std = np.asarray(std, dtype=float)
    columns = [np.ones(len(std)), std] + [np.asarray(dists[t], dtype=float) for t in calibration["conf_terms"]]
    resid = np.clip(np.column_stack(columns) @ np.asarray(calibration["conf_coefs"], dtype=float), 0.0, None)
    return np.exp(-resid / calibration["rmse_cv"])


def vote_margin(p):
    """Confidence of a binary classifier: |2p - 1|, so 0 at p = 0.5 and 1 when every tree agrees."""
    return np.abs(2.0 * np.asarray(p, dtype=float) - 1.0)
