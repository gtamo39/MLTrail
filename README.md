# MLTrail

A local, **MLflow-lite model registry / vault** for trained ML models (sklearn, ChemProp,
REINVENT checkpoints, …). It registers models, versions them, archives their training sets, and
runs predictions on new datasets — all on-machine, no cloud, no tracking server.

Use it two ways:

- **CLI** — `mltrail --add …`, `mltrail --predict …`, etc.
- **Library** — `from mltrail import Registry`; methods return pandas DataFrames for notebooks.

---

## Installation

MLTrail's core dependencies (pandas, numpy, pyyaml, scikit-learn, rdkit, joblib, openpyxl,
pyarrow) are expected to live in a dedicated conda env — **never install to `base`**. In this
setup that env is `ML` (conda, py3.12).

### Option A — get the `mltrail` console command (recommended)

Install the package *without* touching the conda-provided scientific stack:

```bash
conda activate ML
pip install -e . --no-deps      # installs only the `mltrail` entry point
mltrail --list                  # verify
```

### Option B — no install, run from source

Point `PYTHONPATH` at the repo and call the env's python directly:

```bash
PYTHONPATH=/home/gtamo/MLTrail /home/gtamo/miniconda3/envs/ML/bin/python -m mltrail.cli --list
```

### Fresh environment

If you need to build the env from scratch, the pinned versions are in
[`requirements.txt`](requirements.txt):

```bash
conda create -n ML python=3.12
conda activate ML
pip install -r requirements.txt
pip install -e . --no-deps
```

> Optional backends (ChemProp, REINVENT) live in separate envs and are **not** needed for the
> core. Generative models are metadata-only — MLTrail never loads them.

---

## Configuration

All paths and the featurizer wiring live in [`config/config.yaml`](config/config.yaml). This is the
CLI's default (read package-relative, from any working directory), so **edit it in place** to change
the default vault; to run against a *different* config, save a copy elsewhere and pass `--config <path>`:

```yaml
registry_path: data/registry.json        # the JSON vault (created on first --add)
trained_models_dir: data/models           # imported model artifacts, named <id>_v<ver>
training_sets_dir: data/training_sets     # per-model delta parquet chunks
date_format: "%Y%m%d_%H%M%S"

# Featurizers are BUILT IN (MF_2048, H236 — RDKit only), so no wiring is needed by default.
# To override with an external module, add a featurizers section (must be bit-identical):
# featurizers:
#   path: /home/gtamo/Scripts
#   module: Rdkit_tools
#   map:
#     MF_2048: get_MF_bits_from_df
#     H236: compute_H236_features
```

`config.yaml` also has a `chemprop:` section (the chemprop env's python, for the worker) and an `api:`
section (the models that the ML_Hub_API serves).

MLTrail ships **standalone featurizers** (`MF_2048`, `H236`) that depend only on RDKit — it
featurizes on its own, no external path. They are vendored bit-for-bit from the shared
`Rdkit_tools` (a parity test enforces this), and an external module still overrides when
configured. The CLI looks up config in this order: `--config <path>` → MLTrail's own
`config/config.yaml` (package-relative, so the same vault resolves from any working directory) →
built-in defaults.

---

## How to use

### Registering a model

Identity fields (immutable across versions, all mandatory): `experiment_name`,
`experiment_measure`, `unit`, `model_type`, `framework`, `features_type`.

MLTrail **imports** the model into the vault: `--model_path` is the *source* artifact to copy in,
and the stored path is vault-derived as `trained_models_dir/<id>_v<ver>` — so the vault is
self-contained (move/back it up as one folder). Passing `--training_set` archives it alongside,
sliced to `compound_id / smiles / label` (features are reconstructible from SMILES via
`features_type`, so only the label is kept).

```bash
# first registration -> new model, auto id, version 1
mltrail --add \
  --experiment_name solubility \
  --experiment_measure logS \
  --unit "log(mol/L)" \
  --model_type single_task_regression \
  --framework sklearn \
  --features_type H236 \
  --model_path /path/to/solubility_rf.joblib \
  --training_set trainset.csv --smiles_column smiles --compound_id id --label_column logS \
  --comment "RF on H236; internal logD set, salts stripped, 5-fold CV" \
  --metrics R2=0.81 mse=0.12
```

`--comment` is a free-text note documenting what the model/version does; it's stored per version
and shown by `--details`.

`model_type` must be one of: `single_task_regression`, `single_task_classification`,
`multitask_regression`, `multitask_classification`, `generative`. Generative models are
metadata-only: `--model_path` is stored as a verbatim pointer (never copied).

### Versioning the same model

```bash
mltrail --add --id 1 --model_path /path/to/solubility_v2.joblib --metrics R2=0.86   # new version (needs a new artifact)
mltrail --overwrite --id 1 --metrics R2=0.87                                         # fix latest in place (keeps the artifact)
mltrail --delete --id 1                                                              # remove model, all versions, and its vault files
```

### Predicting on a new dataset

```bash
# print predictions to stdout
mltrail --predict --id 1 --dataset new_compounds.csv --smiles_column smiles --compound_id id

# write to a CSV
mltrail --predict --id 1 --dataset new_compounds.sdf --pred_output preds.csv
```

Datasets can be csv / tsv / excel / sdf / parquet. Invalid SMILES yield null predictions (reported
in the summary line).

#### chemprop (D-MPNN) models

chemprop models are registered like any other — `--framework chemprop`, the `--model_path` a trained
chemprop model directory (or a `.pt`/`.ckpt` checkpoint), and `--target_columns` naming the (multitask)
endpoints, which become the prediction output columns. `features_type` says what chemprop gets:

- `smiles`: the SMILES only. chemprop builds its graph from the SMILES.
- `smiles+DS`: the SMILES plus the H237 `DS_` descriptor columns that the model directory's
  `deploy_meta.json` lists in `descriptor_cols` (the ADME chemprop models).

chemprop is not a dependency of MLTrail's own env. So a **worker process**
(`mltrail/chemprop_worker.py`) runs with the chemprop env's python (`chemprop.python` in
`config.yaml`), loads each checkpoint once, and predicts on the CPU. It reads the molecules as
`chemprop predict` does, so it gives the CLI's values (bit for bit in float32). `registry.predict(...)`
starts a worker for the call and stops it at the end; the API keeps one worker alive. A registered
chemprop model predicts through the same `--predict` / `registry.predict(...)` path as sklearn models,
and returns one column per target.

### ML_Hub_API: predictions over HTTP

`mltrail/api.py` serves selected models as a JSON API to other services on this machine (first
client: the chemistry-services hub). Spec: `ADME_ML/docs/2026-10-21_ml-hub-api.md`; delivery report:
[`docs/2026-10-26_ml-hub-api-report.md`](docs/2026-10-26_ml-hub-api-report.md).

- `GET /models`: one object per served model (`key`, `name`, `unit`, `kind`, `positive_class`,
  `confidence`, `version`).
- `POST /models/{key}/predict`: a JSON array of `{"mol_id": str, "mol_smi": str, ...}`. The answer is
  the same array in the same order, each object plus `ppty_predicted` (raw units, or P(positive
  class)) and `ppty_confidence` (in [0, 1], or `null`). A molecule that cannot be scored gets `null`.
- `POST /reload`: load any newer model version now; answers the keys it loaded and every key's version.

The `api:` section of `config/config.yaml` lists the served models: a value model (`value_id`) and
the model and method of the confidence (`confidence_id`, `confidence: conf_recal | vote_margin`).
A bundle that carries its own `transform` and `calibration` is its own confidence model, so it needs
no `confidence_id` (`ppb`, `epsa`). To serve one more vault model, add an entry and restart the
service — the API reads this block only at start.
The shared functions for raw units and confidence are in `mltrail/postprocess.py`.

```bash
# run it by hand (the service does the same; one worker, localhost only)
cd /home/gtamo/MLTrail
OMP_NUM_THREADS=64 /home/gtamo/miniconda3/envs/ML/bin/uvicorn mltrail.api:app --host 127.0.0.1 --port 8060 --workers 1
curl -s http://127.0.0.1:8060/models
```

The API loads every model at start (approximately 15 s), and then follows the registry: a retrain
that adds a version to a served id is picked up with no restart. `api.reload_seconds` (30) says how
often it stats `registry.json`, and `POST /reload` loads a new version at once. The load runs outside
the prediction lock, so no request waits for it, and a request that is running finishes on the model
it started with. The log line of each request names the version that answered (`id32v2+id20v2`).

**A new KEY in `api.models` still needs a restart**, because the config is read only at start. The unit
file [`ml-hub-api.service`](ml-hub-api.service) holds the install commands (they need sudo).

To predict a file of molecules, run the section **Predict through the ML_Hub_API** of
[`vignettes/demo.ipynb`](vignettes/demo.ipynb). It reads a JSON array of `{mol_id, mol_smi}` objects,
posts it in batches of 1,000, and writes the same array with `ppty_predicted` and `ppty_confidence`
added. The cell prints the keys the service serves; set `KEY` to one of them.

### Inspecting the registry

```bash
mltrail --list                                   # id, date, experiment_name, measure, comment (clipped; full in --details)
mltrail --details --id 1                          # every attribute of a model
mltrail --search --framework sklearn              # models matching ANY given identity field
mltrail --trail --id 1 --metrics R2               # a metric across versions (--output_trail to CSV)
```

### Archiving training sets (delta storage)

Stores only rows new versus everything already saved for that model, as timestamped parquet chunks:

```bash
mltrail --save-trainset --id 1 --dataset trainset_v2.csv --dedup_on smiles
```

### From a notebook / script

```python
from mltrail import Registry, load_config

reg = Registry.from_config(load_config("config/config.yaml"))

# `model` is a path (copied into the vault) or an in-memory estimator (joblib.dump'ed)
reg.add(experiment_name="solubility", experiment_measure="logS", unit="log(mol/L)",
        model_type="single_task_regression", framework="sklearn", features_type="H236",
        model=trained_estimator, metrics={"R2": 0.81},
        training_set=train_df, compound_id_column="id", label_column="logS")

reg.list()                       # -> DataFrame
reg.predict(1, "new_compounds.csv", smiles_column="smiles")   # -> DataFrame (path ...)
reg.predict(1, df, smiles_column="smiles", compound_id="compound")   # ... or an in-memory DataFrame
reg.trail("R2", model_id=1)      # -> DataFrame
reg.load_training_set(1)         # -> DataFrame (compound_id, smiles, label)
```

---

## Testing

Tests use the stdlib `unittest` — no `pytest` required:

```bash
PYTHONPATH=/home/gtamo/MLTrail python -m unittest discover -s tests   # all
python tests/test_registry.py                                         # one module
```

`tests/test_api_live.py` checks the API on the real vault (every served model against `predict()`,
and the chemprop worker against the chemprop CLI). It takes approximately 90 s, so it runs only on request:

```bash
MLTRAIL_LIVE_TESTS=1 OMP_NUM_THREADS=64 PYTHONPATH=/home/gtamo/MLTrail python -m unittest tests/test_api_live.py
```

---

## Repo layout

```
mltrail/          config · schema · registry · readers · featurizers · backends · predict · training_sets · cli
                  api (ML_Hub_API) · postprocess (raw units, confidence) · chemprop_worker (runs in the chemprop env)
config/           config.yaml
python/           nb_edit.py — edit a notebook's cells without destroying its outputs
docs/             handoff + the ML_Hub_API delivery report
ml-hub-api.service  systemd unit of the API
vignettes/        demo.ipynb   (public SMILES + synthetic models; mirrors the test suite, and calls the API)
tests/            stdlib unittest suite
wiki/             wiki.md — durable project memory
data/             registry.json + models/ + training_sets/  (gitignored vault)
```
