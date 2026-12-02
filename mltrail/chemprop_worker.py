"""chemprop worker: runs with the chemprop env's python, loads each checkpoint once, predicts on request.

Started by ``mltrail.backends.ChempropWorker``; it never imports mltrail. One JSON request per line on
stdin, one JSON reply per line on stdout:

    {"op": "load", "path": checkpoint}                                -> {"columns": [task, ...]}
    {"op": "predict", "path": checkpoint, "smiles": [...], "x_d": rows | null}
                                                                      -> {"preds": [[value, ...] | null, ...]}
    a failure                                                         -> {"error": "<reason>"}

A molecule is read and batched as ``chemprop predict`` does (the CLI's own ``make_mol``,
``make_dataset`` and ``check_featurizer_matches_model``, batch size from argv, CPU), so the values
are the CLI's values. A SMILES that does not parse, or has no atoms, gets null. The process exits at
the end of its input.
"""
import json
import os
import sys

import numpy as np
import torch
from chemprop import data
from chemprop.cli.predict import check_featurizer_matches_model
from chemprop.cli.utils.parsing import make_dataset
from chemprop.models.utils import load_model, load_output_columns
from chemprop.utils import make_mol
from rdkit import RDLogger


def read_mol(smi):
    """The molecule as the chemprop CLI builds it, or None when it does not parse or has no atoms."""
    try:
        mol = make_mol(smi, False, False, False, False)
    except Exception:
        return None
    return mol if mol.GetNumAtoms() else None


def predict(model, smiles, x_d, batch_size):
    """One list of task values per SMILES (None for a molecule chemprop cannot read)."""
    mols = [read_mol(s) for s in smiles]
    ok = [i for i, m in enumerate(mols) if m is not None]
    preds = [None] * len(smiles)
    if not ok:
        return preds

    # datapoints + batches, as the CLI makes them
    X_d = None if x_d is None else np.asarray(x_d, dtype=np.single)
    dps = [data.MoleculeDatapoint(mol=mols[i], x_d=None if X_d is None else X_d[i]) for i in ok]
    loader = data.build_dataloader(make_dataset(dps), batch_size, 0, shuffle=False, drop_last=False)
    loader = check_featurizer_matches_model(loader, model)

    # forward pass in eval mode
    with torch.inference_mode():
        out = torch.cat([model(b.bmg, b.V_d, b.X_d) for b in loader]).tolist()
    for i, row in zip(ok, out):
        preds[i] = row
    return preds


def main():
    """Serve load / drop / predict requests from stdin until it closes."""
    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 64

    # replies on the real stdout; any other output goes to stderr
    reply_to = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    RDLogger.DisableLog("rdApp.*")

    models = {}
    for line in sys.stdin:
        req = json.loads(line)
        try:
            if req["op"] == "load":
                models[req["path"]] = load_model(req["path"]).eval()
                columns = load_output_columns(req["path"]) or [f"pred_{j}" for j in range(models[req["path"]].n_tasks)]
                reply = {"columns": columns}
            elif req["op"] == "drop":
                models.pop(req["path"], None)
                reply = {"dropped": True}
            else:
                reply = {"preds": predict(models[req["path"]], req["smiles"], req["x_d"], batch_size)}
        except Exception as e:
            reply = {"error": f"{type(e).__name__}: {e}" if req.get("op") == "load" else type(e).__name__}
        reply_to.write(json.dumps(reply) + "\n")
        reply_to.flush()


if __name__ == "__main__":
    main()
