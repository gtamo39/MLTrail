# MLTrail — Project Wiki

Durable memory for this repo. Aggregate facts only (no SMILES / compound IDs / per-compound values).

## Purpose
MLTrail is a local, MLflow-lite **model registry / vault** for trained ML models (sklearn, ChemProp,
REINVENT checkpoints, …). It registers models, versions them, and predicts properties on new datasets.
Usable from the CLI (`mltrail --...`) and imported in notebooks (methods return DataFrames).

## Status (2026-12-02) — the API loads a new model version without a restart
- **How it works.** `Service.refresh()` stats `registry.json`; when the mtime or the size moved, it
  compares each served key's `(id, version)` stamp with the registry and loads only the entries that
  changed. `api.reload_seconds: 30` runs it in a daemon thread; `POST /reload` runs it at once and
  answers the keys it loaded plus every key's version.
- **No request waits.** The load runs outside the prediction lock, and the swap rebinds the whole
  `models` dict — a reader never sees it change, and a running request finishes on the entry it
  started with. One forest loads in 0.04 s (35 MB, 200 trees) to 1.24 s (147 MB, 1000 trees).
- **A load that fails keeps the running model.** The reason goes to `errors` and to the log, and the
  old entry keeps answering. `refresh` returns early while the file mark is unchanged, so a broken
  version is retried only when the registry changes again — no warning loop.
- **The old chemprop checkpoint is freed.** `chemprop_worker.py` learned `op: drop`, and `refresh`
  drops every checkpoint no entry holds. Without it the worker would keep one copy per retrain.
- **Each request line names the model that answered**: `mltrail.api epsa id49v1 n=3 null=0 0.4s`.
- **CAUTION: a new KEY still needs a restart.** `api.models` is read only at start.
- **Verified.** 6 tests in `tests/test_api_reload.py` (no change, a newer version, a version that
  cannot load, the chemprop drop, the watcher thread, `POST /reload`); 92 tests pass. End to end on
  the real vault: a second instance on port 8061, pointed at a COPY of `registry.json`, loaded all 13
  models, then picked up a fake id 49 v2 within 5 s — no restart, and the vault untouched.
- **The 3 Px models moved under us (2026-12-02 07:41).** ids 18, 19 and 47 are now **v2**
  ("H237; BMS out; contaminants + fbx_independent out (DROP_CM2RM); rebuild 2026-12-02"), with
  roc_auc 0.714 / 0.641 / 0.795 (v1: 0.681 / 0.645 / 0.805). The cohort definitions do not change, so
  the `positive_class` strings stay as they are. The probe loaded all three v2 bundles without error.
  The live service still answers with v1, because it has not restarted since.

## Status (2026-12-02) — ePSA joins the API, and the Px keys get their project names
- **New vault model.** `adme_epsa_h237` is **id 49 v1** (20261202_055538): sklearn random forest on
  H237, `single_task_regression`, unit `ePSA A^2`, transform `identity`, 397 training rows,
  rmse_cv 7.63, r2_cv 0.908, rho_cv 0.951. The ADME session deployed it from `config/config_epsa.yaml`.
- **Served as the key `epsa`.** `api.models` of `config/config.yaml` now holds
  `{name: ePSA, unit: 'A^2', value_id: 49, confidence: conf_recal}`. The bundle carries its own
  `transform` and `calibration`, so the entry needs **no `confidence_id`** — the same shape as `ppb`.
  Checked outside the service with `load_entry` + `score`: 2 public molecules give a value and a
  confidence, and a SMILES that RDKit cannot read gives null on both.
- **CAUTION: the API reads `api.models` only at start.** A new key needs
  `sudo systemctl restart ml-hub-api` (about 15 s). That restart is still open.
- **CAUTION: the served confidence is the std-only line.** Model 49 also carries
  `conf_terms: ['d_train']` and `conf_coefs` (3 coefficients on uq_std + the Tanimoto distance to the
  training rows; `DEPLOY.confidence_terms` in the ADME config). `mltrail.postprocess.conf_recal` uses
  `recal_a + recal_b*std` only, as for every other served model. So the API confidence differs from a
  webapp that reads `conf_coefs`. The value is unaffected.
- **Notebook.** The section **Predict through the ML_Hub_API** of `vignettes/demo.ipynb` prints the
  served keys first, and `KEY` defaults to `"epsa"`. `nb_edit.py apply` wrote the two cells by id
  (10a5a2d6 markdown, ea58d41e code) — the id problem of 2026-12-02 is gone.
- **The 3 Px classifiers are served, under their project names** (user's choice, 2026-12-02):
  `px_whispers` = id 19 (`Px_activity_1_12_rf_H237`), `px_music` = id 18
  (`Px_activity_non_silent_rf_H237`), `px_high` = id 47 (`Px_activity_high_25`). All three are sklearn
  `single_task_classification` on H237, so each is its own confidence model with `vote_margin`.
  CAUTION: **the key `px_activity` is gone.** The hub must call `px_whispers`.
- **The `positive_class` strings come from the training code** (`MS_ML/python/MS_build_ML.py`):
  `1 <= ndown <= 12` (whispers), `ndown > 0` (music), `ndown > 25` (high). The old API string said
  `n_down`; the config now says `ndown`, as the source does. `MS_ML/config/config.yaml` holds the same
  3 model names, and names the Whispers library after the 1-12 model.
- **Checked outside the service** with `load_entry` + `score`: each Px key gives a probability and a
  `vote_margin` confidence for 2 public molecules, and null for a SMILES that RDKit cannot read.
  The vote margins equal |2p - 1| on those rows.
- **The API serves 13 models after the restart** (10 before): 9 ADME + epsa + 3 Px.
- **Open, in the ADME repo:** `MLTRAIL_IDS.rf.epsa` of `config/config_epsa.yaml` is still `null`;
  the deploy prints the id to paste back, and id 49 is that id.

## Status (2026-11-23) — ML_Hub_API runs as a systemd service
- **Live.** The user ran the sudo install, so `/etc/systemd/system/ml-hub-api.service` is **enabled**
  (it starts again after a reboot) and active since 15:21:52 EST. The main process runs as gtamo with
  `OMP_NUM_THREADS=64`, and the chemprop worker is its child. Startup 14 s, all 10 models loaded.
  Memory: API 4.8 GB + worker 0.9 GB of RSS; the cgroup shows 10.7 GB, because it counts the page
  cache of the model files. No GPU.
- **Re-verified against the running service** (not only the manual start of 2026-10-26): `GET /models`
  15 ms with the 7 keys; the spec's mixed batch 200 with nulls on rows 2-3; 404 / `[]` / 422 as the spec
  asks; 1,000 public molecules on hlm 21.9 s, the repeat byte-identical, no NaN or Infinity; `/models`
  0.070 s at most during that request; the journal holds 0 of 978 SMILES and 0 of 1,003 mol_ids, and no
  RDKit or descriptastorus line. The `version` strings equal those of 2026-10-26: no model was retrained.
- **Client code (2026-12-02):** the section **Predict through the ML_Hub_API** of `vignettes/demo.ipynb`
  (cells 26-27, before the assertions) reads a JSON array of `{mol_id, mol_smi}`, posts it in batches of
  1,000, and writes the answers as JSON. `json` and `urllib.request` joined the notebook's import cell.
  The cell runs twice with the same result, and gives nulls for a SMILES that RDKit cannot read.
  Verified earlier, in the same code: 1,500 molecules split into 2 requests keep the input order, and
  the repeated molecules get equal numbers.
- **`nb_edit.py` cannot edit this notebook's cells** (2026-12-02): `vignettes/demo.ipynb` carried **no
  cell ids**, and `apply` matches by id, so it refused every cell; `apply` also never adds a cell. The
  notebook held **no outputs**, so a script added the 2 cells directly and lost nothing. An editor
  (VS Code or Jupyter) then saved the file and gave 26 of the 30 cells an id, so `nb_edit` works on it
  from now on. CAUTION: close the notebook in the editor before any script writes it.
- **Operations.** The log is the journal: `journalctl -u ml-hub-api -f`, one line per request
  (`mltrail.api <key> n=<mols> null=<nulls> <seconds>s`; the seconds include any wait for the lock).
  CAUTION: the API reads the model versions only at startup. Restart the service after every retrain,
  and give it about 15 s before the first request.
- **Restart verified (2026-12-02):** the service runs under a new main pid, started 16:12:56 EST on
  2026-11-23, and it answers. So every "Done when" check of the spec now passes.
- **The API serves 13 of the 26 vault models** after the restart of 2026-12-02 (10 before). The Px
  models 1, 4 and 6 stay out; reach them with `--predict --id <n>` or `reg.predict(...)`.
  CAUTION: `Px_activity_1_12_rf` is id 6 (H236), not the served id 19 (H237, key `px_whispers`).
  The two give different numbers.
- **Open:** the hub owner (fchevillard) writes the hub-side client; the report
  `docs/2026-10-26_ml-hub-api-report.md` carries a 2026-11-23 update at its top. The ADME session moves
  its webapp to `mltrail.postprocess`. The commit `253ce97` still says "added API untested".

## Status (2026-10-26) — ML_Hub_API built + tested
- **Built:** `mltrail/api.py` (FastAPI, `127.0.0.1:8060`, env `ML`, one uvicorn worker), the hub's
  prediction API (spec `ADME_ML/docs/2026-10-21_ml-hub-api.md`, hub owner fchevillard; brief
  `docs/handoff.md`). "ML_hub" = MLTrail. It lives **inside this repo** (deviation from spec step 1).
  Report for the hub owner: `docs/2026-10-26_ml-hub-api-report.md`. Unit: `ml-hub-api.service`.
- **Design:** `predict()` = `load_predictor` (load once) + `predict_frame` (featurize, align, predict);
  the API calls the same two, so parity holds by construction. `load_model` returns the whole bundle
  (`calibration`, `transform`, ...) and sets forests to `n_jobs=1` (fixed tree order). Shared
  `mltrail/postprocess.py`: `inverse_transform`, `tree_std`, `conf_recal`, `vote_margin` (the ADME
  webapp formulas, to be reused by its session). Per request: H237 once, value model, then the
  confidence model; one lock serialises predictions; `/models` reads memory only.
- **chemprop now runs in a worker** (`mltrail/chemprop_worker.py`, chemprop env, CPU, config
  `chemprop.python` + `batch_size: 64`): loads each checkpoint once, JSON lines on stdin/stdout,
  stderr to /dev/null, errors carry no SMILES. `predict()` uses a one-shot worker (about 6 s per call),
  the API one long-lived worker. It replaced the CLI path (`chemprop_predict` is gone). `smiles+DS`
  models get the `DS_` columns of `deploy_meta.json`; a SMILES with no atoms gets null.
- **Logs:** the API mutes RDKit (`RDLogger.DisableLog`) and descriptastorus (level above CRITICAL —
  `.disabled = True` does not hold: `dictConfig` in uvicorn sets `disabled = False` on every logger it
  does not name). descriptastorus otherwise logs the failing SMILES (`DescriptorGenerator`, `applyFunc`).
- **Verified on bizon (2026-10-26):** every "Done when" check of the spec except the systemd restart
  (needs sudo): 1,000 public molecules 20.7-21.9 s per model (limit 60 s), repeat byte-identical,
  `/models` max 0.098 s during a 1,000-molecule request, two parallel requests byte-identical (42.8 s
  together), 0 SMILES / 0 mol_ids in the log, parity < 1e-6 on 20 public molecules for all 10 models.
  RSS: API 5.1 GB + worker 1.0 GB, no GPU. Startup about 13 s.
- **Tests:** 76 (`discover`, 1.9 s) + 4 live on the real vault (`MLTRAIL_LIVE_TESTS=1`, about 90 s).
- **Open:** the hub owner installs the unit (sudo) and writes the hub-side client. The ADME session
  switches its webapp to `mltrail.postprocess` (and may use the worker). MF_2048 keeps an empty SMILES
  as an all-zero fingerprint, so an MF_2048 model in `api.models` would score `""` (H236/H237 drop it).

## Decisions and findings (2026-10-22) — ML_Hub_API
- **User decisions (2026-10-22):** `/models` lists 10 entries = the 9 ADME endpoints + Px id 19, with
  **the same models as the ADME webapp** (ADME config `webapp.value_model`, `MLTRAIL_IDS`, `extra_models`):
  value = chemprop for 8 (sol 32, logd 31, hlm 28, mlm 29, rlm 30, caco2 33, mdck 34, mdck_inh 46), RF for
  ppb (27); confidence = RF `conf_recal` for all 9 (ids 20-27, 36), **rlm returned as is**; Px id 19
  confidence = vote margin `|2p-1|`. Values in **raw units** through one shared inverse transform.
- **Findings (2026-10-22):**
  - Each ADME RF bundle stores `transform`, `unit` and `calibration {rmse_cv, recal_a, recal_b, label_std}`;
    each chemprop `deploy_meta.json` stores `transform`, `unit`, `tasks`, `target_index` and 200
    `descriptor_cols`. So the inverse transform can read the model, not a copy of the ADME config.
  - RF regressors have `n_jobs=32`: `model.predict` adds the tree outputs in thread order, so 19/19 repeat
    calls differed in the last bits (max 1.6e-15, synthetic input). MUST 9 needs a fixed tree order.
  - chemprop in-process (chemprop env; the CLI's own `make_dataset` + `check_featurizer_matches_model`,
    batch 64, CPU) = the CLI **bit for bit in float32**, and deterministic (public molecules, id 28). The
    CLI's CSV round trip loses up to 8.6e-8 (float32 repr), about 2e-4 in raw clearance units, so the API
    and `predict()` need **one** chemprop code path to pass the 1e-6 parity check.
  - Timings, 1,000 public molecules, `OMP_NUM_THREADS=64`: h237 17.4 s; chemprop CLI 6.9 s per call
    (start + load); chemprop in-process 0.4 s; RF forest 0.06 s (threaded), per-tree loop 0.2 s.
  - chemprop env = chemprop 2.2.4, torch 2.13, rdkit 2023.09.6, sklearn 1.9.0, no fastapi: the API runs
    in `ML`, chemprop stays in its own process. The webapp's chemprop calls use the CLI default
    accelerator (`auto`, so GPU); MLTrail's config says `cpu`.
  - `chemprop.utils.make_mol` raises an error whose message holds the SMILES: never log worker errors.
  - (2026-10-26) Before the worker, `predict()` on a chemprop id (28-35, 46) **failed**: `RuntimeError:
    mat1 and mat2 shapes cannot be multiplied (3x300 and 500x300)`. The model wants 300 graph + 200 DS_
    inputs; the CLI path sent SMILES only. Fixed by the worker. The CLI writes float32 as its shortest
    text (`2.4871` for 2.4870998859405518).
  - With `n_jobs=1`, 10 repeat forest calls are bit-identical, and equal the webapp's per-tree mean bit for bit.

- **(2026-12-02) The four answer field names stay as they are:** `mol_id`, `mol_smi`,
  `ppty_predicted`, `ppty_confidence`. The user asked about `compound / smiles / prediction /
  confidence`, then kept the spec names. Provenance: the names come only from
  `ADME_ML/docs/2026-10-21_ml-hub-api.md` — line 93 "echo every input key unchanged", line 96 "add
  exactly two keys", line 36 "the hub matches answers by position and checks `mol_id`". No ADME_ML
  code file uses them, so they live at this boundary only. fchevillard's client runs on this machine
  (`serac-chemistry-services.service`, user fchevillard, port 8001), but its source is unreadable to
  us, so no rename can be checked against it: a rename needs his agreement. The API log holds 14
  predictions in 30 days (8 on the old `px_activity` key) — our own demo and tests, not hub traffic.
  To read other names in a notebook, rename the frame after the answer, never the API.

## Status (2026-08-12)
- **New built-in featurizer `H237` = H236 + the descriptastorus RDKit2D block** (`featurizers.py:h237`,
  registered in `BUILTIN_FEATURIZERS`). `df[compound, smiles] -> df[compound, <4269 H236 cols>, DS_*]`
  = 4,469 features; descriptors are CDF-**normalised** to [0,1] (`normalized=True`, the setting the
  models are trained with) and prefixed `DS_` because descriptastorus emits names that collide with
  H236's own `TPSA` / `LogP`. Vendored from `Rdkit_tools.compute_H237_features` (serial path) and
  **parity-verified: max |diff| 0.000e+00 over all 4,469 columns**, same column order, same
  unparseable-SMILES drop. **Tests: 53** — added `test_h237_parity` + `test_h237_is_h236_plus_descriptor_block`
  (both skip cleanly without descriptastorus) and the `H237` entry in `helpers.EXTERNAL_FEATURIZERS`.
  ⚠ Unlike the other built-ins this one needs the **optional** `descriptastorus` package (added to
  `requirements.txt`, pinned to commit `9a19034`, not on PyPI); H236 / MF_2048 are unaffected and an
  H237 predict without it raises a clear ImportError. Motivation: MS_ML switched `FEATURES_TYPE` to
  H237, so models trained there were unpredictable through `registry.predict` until this existed.

## Status (2026-07-19)
- *(Superseded 2026-10-26: the CLI path below is replaced by the chemprop worker, see the top. Ids 15
  and 16 are no longer in the vault; the ADME chemprop models are now ids 28-35 and 46.)*
- **chemprop backend: built + tested (prediction now real, no longer a stub).** Registered chemprop
  models predict through the same `registry.predict(...)` / `--predict` path as sklearn. Design: chemprop
  is **not** loaded in-process (its Python inference API is version-fragile and it may be absent in the
  caller's env) — instead **shell out to a chemprop CLI**. New `backends.chemprop_predict` +
  `resolve_checkpoint` (a model **dir** resolves to its exported `best*.pt` over raw `.ckpt`); `predict.py`
  branches on `framework=='chemprop'` (skips featurizer/align, RDKit-filters unparseable SMILES → null rows,
  merges preds back by row key). New config section `chemprop:` (`cli:` executable path, `accelerator:`
  cpu|gpu|auto; cpu default — safe for small batches, no GPU contention). New schema field
  `target_columns` (VERSION_OPTIONAL) = ordered multitask endpoint names → prediction output columns.
  Works **cross-env**: from `ML` it shells to the chemprop-env binary; from `chemprop` env `chemprop` is on
  PATH (mltrail is already installed there, editable). **Tests: 51** (`tests/test_chemprop.py`, CLI mocked
  — no GPU/real model needed). Smoke-verified end-to-end: real ADME clearance D-MPNN (hlm,mlm,rlm)
  registered + predicted public SMILES from the `ML` env in ~6.5s on CPU. ChemProp registration in the
  ADME repo via `run_Chemprop_SystematicGroups.py --register [--groupings ...]` (framework=chemprop,
  model_type=multitask_regression, model=grouping dir, target_columns=endpoints; idempotent; runs
  deploy-sanity).
- **Production vault now holds 2 chemprop models** (alongside the 8 RF single-task `adme_<ep>` models):
  `adme_mt_clearance` (id=15, targets hlm/mlm/rlm) and `adme_mt_all8` (id=16, all 8 endpoints), both
  deploy-sanity 3/3. `adme_mt_all8` predicts all 8 endpoints in one `registry.predict(...)` call →
  columns `smiles, compound, <8 endpoints>` (modelling space, no inverse transform — same as RF). These
  are the ADME temporal deploy artifacts; sol_logd grouping deliberately not registered (lost to all8).

## Status (2026-07-14)
- **Standalone built-in featurizers: built + parity-tested.** `MF_2048` + `H236` are now vendored **verbatim** into `mltrail/featurizers.py` (RDKit-only, no `tqdm`), so MLTrail featurizes with **no `/home/gtamo/Scripts` path**. Built-ins are the **default**; an external `featurizers.module`+`map` still overrides. Parity test (`tests/test_featurizers.py`) asserts built-in == `Rdkit_tools` bit-for-bit (skips if unavailable). **43 tests** now. Default `config.yaml`/`DEFAULTS` no longer configure an external module.

## Status (2026-07-10)
- **Managed artifacts (vault-owned files): built + tested.** `registry.add` now **imports** the model into `trained_models_dir` and (optionally) archives the training set — the vault is self-contained, not a bag of pointers. See "Managed-artifact storage" below. Tests: **37 passing** (was 32). CLI add→predict→delete smoke-tested on an isolated temp vault.

## Status (2026-07-06)
- **Registry core: built + smoke-tested** (synthetic metadata). Files: `mltrail/{registry,schema,config}.py`.
- **Predict half: built + smoke-tested** (public SMILES, tiny models). Files: `mltrail/{readers,featurizers,backends,predict}.py`. Verified: MF_2048 + H236 regression (incl. feature_cols reindex), classification (prediction+probability), generative→error, model_path override, invalid-SMILES→null, csv/sdf reading.
- **CLI + packaging: built + tested** — `mltrail/cli.py`, `pyproject.toml` (`mltrail` console entry point). All verbs exercised: add / overwrite / predict / list / details / search / trail / **delete** / **save-trainset**.
- **Training-set delta storage: built + tested** — `mltrail/training_sets.py`. Per-model folder of timestamped parquet chunks; `save_training_set` runs an internal dedup check and writes only rows not already stored (across all versions); `load_training_set` concats chunks → the full set. Needs `pyarrow`.
- **Tests: 32 passing** — stdlib `unittest` (matches Px_interface style): `tests/{helpers,test_schema,test_registry,test_predict,test_training_sets}.py`. Runs directly in the `ML` env — **no pytest needed**. `test_predict` builds models + runs all predictions once (module cache + setUpClass); assertions read the cache.
- **Demo notebook: built + executed clean** — `vignettes/demo.ipynb` (public SMILES + synthetic models, outputs cleared). Mirrors the test suite.
- **v0.1 feature-complete.** Open follow-ups: pin `requirements.txt` fully, optional applicability-domain/confidence on predictions. (~~real ChemProp backend~~ — DONE 2026-07-19, see top; predicts via a chemprop CLI, not the `reinvent` env.)

## How to run
- Notebook/CLI need `PYTHONPATH=/home/gtamo/MLTrail` + the `ML` env python, OR `pip install -e . --no-deps` into `ML` (gives the `mltrail` command).
- Tests: from the repo root, `PYTHONPATH=/home/gtamo/MLTrail python -m unittest discover -s tests` (runs in the `ML` env; or `python tests/test_registry.py` for one module).
  Live vault checks (API parity + worker vs CLI, about 90 s): add `MLTRAIL_LIVE_TESTS=1` and run `tests/test_api_live.py`.
- API by hand: `OMP_NUM_THREADS=64 /home/gtamo/miniconda3/envs/ML/bin/uvicorn mltrail.api:app --host 127.0.0.1 --port 8060 --workers 1` from the repo root (the unit `ml-hub-api.service` does the same).
- Always set `OMP_NUM_THREADS=64` on bizon (256 cores > the OpenBLAS cap of 128: numpy/sklearn crash).

## Environment
- **Home env = `ML`** (conda, py3.12): has pandas, numpy, pyyaml, sklearn, rdkit, joblib, openpyxl. **Missing `pytest`** (user to install when we add tests).
- `reinvent` env (py3.10) has chemprop + reinvent + pytest (different interpreter).
- **chemprop prediction** (2026-10-26) runs in `mltrail/chemprop_worker.py`, started with the
  `chemprop` env's python (config `chemprop.python`; chemprop 2.2.4, rdkit 2023.09.6). No `import
  chemprop` in `ML`. The worker reuses the chemprop CLI's own functions, so a chemprop upgrade can
  break it: re-run the live test (worker == CLI) after one.
- `ML` also has fastapi 0.141.1, uvicorn 0.52.4, pydantic 2.13.4 (the API; no telemetry). No `httpx`,
  so the API tests start uvicorn in a thread and call it with `urllib`.
- **Never install to `base`.** Run MLTrail with `PYTHONPATH=/home/gtamo/MLTrail /home/gtamo/miniconda3/envs/ML/bin/python`.

## Locked design decisions
- Tool name: **`mltrail`** everywhere.
- **`framework`** is a mandatory field (sklearn/chemprop/reinvent/…), separate from `model_type` (the ML task). model_type drives output formatting; framework drives load/predict dispatch.
- **chemprop dispatch (2026-10-26, was the CLI since 2026-07-19)**: `load_predictor` loads the checkpoint into a `backends.ChempropWorker` (one process in the chemprop env; `predict()` opens one per call, the API keeps one). `features_type: smiles` → SMILES only; `smiles+DS` → H237 runs first and its `DS_` columns from `deploy_meta.json` go along. A model **dir** resolves to its exported `best*.pt` via `resolve_checkpoint`. Version field **`target_columns`** names the multitask output columns; unparseable or empty SMILES → null rows (same contract as the tabular path).
- **One code path for predict() and the API** (2026-10-26): the API calls `load_predictor` + `predict_frame`, never its own copy, so the spec's parity holds by construction.
- **Versioning**: registry keyed by integer `id`; each model holds `versions[]`.
  - `--add` (no id) → new model, auto id, v1.
  - `--add --id` → **new version**; identity fields immutable (error on change); version fields NOT inherited; missing `metrics` → `"N/A"` + warning (fixable later via `--overwrite`).
  - `--overwrite --id` → replace the **latest version in place** (history kept; identity may change).
  - `--delete --id` → remove a model and its **entire version trail**; `next_id` is never reused.
  - `--trail` groups by `id`.
- **Generative models** (`model_type: generative`, e.g. REINVENT) are **metadata-only**: `--predict`/`--generate` raise an error. Never loaded → the `reinvent` env is never needed by MLTrail.
- `metrics` stored as a **dict** `{name: value}` (not parallel lists).
- `df_pred` stored as a **path** (`df_pred_path`), never inline.
- Date format `%Y%m%d_%H%M%S`.

## Managed-artifact storage (2026-07-10)
`add()` takes ownership of the artifact; `model_path` is **vault-derived, not caller-set**.
- **`add(model=..., training_set=None, smiles_column, compound_id_column, label_column, dedup_on)`.**
  `model` is a **path** (copied verbatim into the vault; file keeps its extension, a dir is `copytree`'d) or an **object** (`joblib.dump`'ed). Stored path = `trained_models_dir/<id>_v<ver><ext>`. Helper: `backends.save_model(model, dest_dir, id, version)`.
- **New version (`--add --id`) requires a fresh `model`** — no artifact ⇒ `ValidationError` (never inherits the prior file). **`--overwrite`** without a `model` keeps the existing artifact.
- **Generative models are the exception**: `model_path` is stored as a **verbatim pointer** (not copied — they live in the `reinvent` env, outside the vault).
- **`training_set`** (DataFrame/path) is sliced to canonical **`[compound_id, smiles, label]`** via the column-name params and fed to the existing delta-chunk archive (default `dedup_on=["smiles"]`). Features are NOT stored — they're reconstructible from `smiles` via `features_type`; the **label is not** (it's the measured value), so it must be kept.
- **`delete()`** now also removes the model artifacts (only those inside `trained_models_dir`) and the `training_sets_dir/<id>` folder; `next_id` still never reused.
- **Validation**: `validate_new_model` checks identity fields only; artifact presence is enforced by the Registry.
- **CLI**: `--model_path` now means *source artifact to import* (add) / *load override* (predict); new `--training_set` + `--label_column` (reuse `--smiles_column` / `--compound_id`). `config.yaml`/`DEFAULTS` gain `trained_models_dir`.

## Registry schema (on disk)
`{"next_id": int, "models": {"<id>": {id, <identity...>, "versions": [<version...>]}}}`
- **Identity (immutable across versions, all mandatory):** experiment_name, experiment_measure, unit, model_type, framework, features_type.
- **Version fields:** model_path (mandatory), + optional dataset_path, comment, df_pred_path, metrics. Plus auto `version`, `date`. (`comment` = free-text note on what the model/version does; CLI `--comment`, shown by `--details`. Renamed from `comments` 2026-07-14.)
- **`--list` / `reg.list()` columns (2026-08-18):** `id, date, experiment_name, experiment_measure, comment` (latest version's `comment`, blank if none). The CLI table clips each cell to 60 chars with `…` for readability (display only; `reg.list()` returns full text, `--details` shows the whole comment). Same clipping applies to `--search`.

## Featurizers (features_type → callable)
**Built-in and standalone by default** — vendored verbatim into `mltrail/featurizers.py` (RDKit only), so no external path is needed. `BUILTIN_FEATURIZERS = {"MF_2048": morgan_2048, "H236": h236, "H237": h237, "smiles+DS": h237}` (`smiles+DS` = a chemprop model that takes the H237 `DS_` block, 2026-10-26). `get_featurizer` resolves built-ins unless the config's `featurizers` section names a `module` that maps the type (then that external module **overrides** — the original parity-with-training escape hatch). Contract: `df[compound, smiles] → df[compound, <feature cols>]`.
Vendored from **`/home/gtamo/Scripts/Rdkit_tools.py`** (`get_MF_bits_from_df` / `compute_H236_features` / `compute_H237_features`); a parity test (`tests/test_featurizers.py`) asserts built-in == external bit-for-bit and guards RDKit-version drift.
- **`MF_2048`** = `morgan_2048(df, nBits=2048, radius=2)` → `compound | F0..F2047` (Morgan/ECFP4, int8; `GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)`).
- **`H236`** = `h236(df)` → **4269 features**: `F0..F2047` (Morgan) + `Hba,Hbd,MW,TPSA,LogP,NRB` (6 physchem) + `MACCS_0..166` (167) + `AP_0..AP2047` (hashed AtomPair). The H236 *model* uses a >2%-prevalence subset selected by `_build_feature_columns(mf, 'multi_fp_champion', 0.02)` in `MS_ML/python/compute_R2_for_all_genes.py`; the featurizer returns the full universe and the model's stored `feature_cols` selects the subset.
- **`H237`** = `h237(df, normalized=True, prefix='DS_')` → **every H236 column + ~200 `DS_*` descriptors** (descriptastorus RDKit2D). CDF-normalized ([0,1]) by default; `DS_` prefix avoids collisions with H236's `TPSA`/`LogP`. Vendored from `compute_H237_features` (serial path). **Needs the optional `descriptastorus` package** (in `requirements.txt`, pinned to commit `9a19034`, not on PyPI) — MF_2048/H236 work without it; an H237 call without it raises a clear ImportError. Its parity + shape tests skip cleanly when it's absent.

## Predict input (2026-07-14)
`registry.predict(dataset, ...)` / `readers.read_dataset` accept a **file path** (csv/tsv/excel/sdf) **or an in-memory `pd.DataFrame`** (standardized in place, no file I/O) — pass a frame directly, no temp-CSV round-trip. DataFrame/tabular inputs need `smiles_column`; `compound_id` optional (row index if absent/"n/a").

## Model artifact format (critical for the sklearn backend)
MS_ML production sklearn models are saved as a **dict**, not a bare estimator:
`joblib.dump({'model': est, 'feature_cols': [...], 'features': 'H236', 'sklearn_ver': ...})`.
Backend must: load dict → take `model` + `feature_cols` → featurize to the universe → **reindex to `feature_cols` (order matters, missing bits → 0)** → predict. Bare estimators (no dict) are also supported (no reindex).
Since 2026-10-26 `load_model` returns the whole bundle as a dict (`model`, `feature_cols`, plus extras: the ADME RF bundles carry `endpoint`, `transform`, `unit`, `calibration`, `n_train`; Px bundles carry `task`, `positive`, `class_counts`) and sets a forest to `n_jobs=1`.

## Config (config/config.yaml)
`registry_path`, `trained_models_dir`, `training_sets_dir`, `date_format`, and an **optional** `featurizers: {path, module, map}` (omitted by default → built-in featurizers; present → external override).
`chemprop: {python, batch_size}` (2026-10-26; replaced `cli`/`accelerator`). `api: {max_batch, confidence_text, models}`: per key `name`, `unit`, `value_id`, `confidence_id` (default value_id), `confidence` (conf_recal | vote_margin | null), `positive_class`. Host and port live in the unit's `ExecStart`, not in the config.
CLI config resolution (2026-07-14): `--config <path>` → MLTrail's **package-relative** `config/config.yaml`
(`Path(__file__).parent.parent/config/config.yaml` in `cli._resolve_config`, so the same vault resolves
from any CWD — not the CWD's own `config.yaml`) → built-in defaults.

## Training-set delta storage
`training_sets_dir/<model_id>/<timestamp>_<idx>.parquet` — one chunk per save, holding only rows new vs. all prior chunks. Dedup key defaults to the full row; `dedup_on=[cols]` (e.g. `["smiles"]`) dedups by identity instead. Scope is per-model (accumulates across versions). `--save-trainset --id N --dataset f [--dedup_on smiles]`; API: `reg.save_training_set(id, df_or_path)` / `reg.load_training_set(id)`. Model entry gains a `training_set_dir` key (surfaced by `--details`).

## Repo layout
`mltrail/`: `__init__` (exposes Registry, load_config, predict), `config`, `schema`, `registry`, `readers`, `featurizers`, `backends`, `predict`, `training_sets`, `cli`, `api` (ML_Hub_API), `postprocess` (raw units + confidence), `chemprop_worker` (runs in the chemprop env, never imported by mltrail).
`config/config.yaml` · `vignettes/demo.ipynb` · `tests/` · `wiki/` · `docs/` (handoff + API report) · `ml-hub-api.service` · `data/specs.txt` (vault `data/registry.json` + `data/training_sets/` gitignored). The live vault is `/data2/MLTrail_vault` (a separate mount).

## ePSA API parity test on internal data (2026-12-02, `tests/test_api_epsa_internal.py`)
Checks `POST /models/epsa/predict` against the ADME_ML round-trip cell (`Bioavailability_preds.ipynb` cell `d2dd5700`): load the bundle, re-featurize with H237, `align_features`, predict. Result on the live vault: 397 internal compounds, 0 nulls, max |api - round trip| = **0.0 exactly**, value sd 24.374 (so the match is not a constant).

**Opt-in twice over.** This is the ONLY test that reads project data — the internal SMILES archived with the ePSA model. Gate: `MLTRAIL_INTERNAL_TESTS=1`, separate from `MLTRAIL_LIVE_TESTS`. It never prints a SMILES, a compound id or a per-compound value; every assertion is a count or one scalar. The default `discover -s tests` run is unaffected: 86 tests, 10 skipped.

**A redeploy cannot break it.** Nothing is a frozen number. The test reads the served artifact from `GET /models` (`"id49 v1 (20261202_055538)"`), parses the version, and builds its reference with `details(id, version=...)`. Both sides then come from ONE artifact, so a new model version moves them together. This is why the tolerance is 1e-6 and not a correlation: a loose R² would still pass with a mis-ordered feature column, which is the failure the test exists to catch.

**★ GAP CLOSED, same day.** It was: `CONFIDENCE_METHODS` offered `conf_recal` and `vote_margin` only, so vault model 49 served plain `conf_recal` while the ADME webapp served the distance formula — one model, two confidences. The two tests that pinned it are now inverted: they assert the API serves what the bundle was calibrated with. See the next section.

## conf_dist — the served confidence takes chemical distance (2026-12-02)
`exp(-max(0, a + b*std + one coefficient per distance term) / rmse_cv)`. Each term is the nearest-neighbour Tanimoto distance from the molecule to a training block the bundle names in `ref_ids`; the API rebuilds those fingerprints once at startup from the archived training set. The tree spread says how much the forest disagrees with itself; it does not say whether the molecule looks like anything the forest saw.

**Added:** `postprocess.morgan_bits` / `nn_tanimoto_dist` / `conf_dist`; `api.reference_bits` + `api.confidence_text`; `CONFIDENCE_METHODS` gains `conf_dist`; `config/config.yaml` gains the `conf_dist` sentence and flips `epsa` and `chromlogd` to it.

**`morgan_bits` reproduces the `F*` block of H236/H237** — radius 2, 2048 bits, `includeChirality=True`, the same generator `featurizers.h236` uses. Verified bit-for-bit against `ADME_ML/python/functions.py` by an always-on parity test, which also checks `conf_dist` against `fn.conf_from_terms` (they agree to ~1e-16; the two build the design matrix differently).

**Resolution is explicit, with a safe degrade.** The config asks for `conf_dist`. A bundle with no `conf_terms`, or whose `ref_ids` names a compound the archive does not hold, logs a WARN and serves `conf_recal` — the endpoint is never dropped. A SHORTER reference block would shift every distance off the plane the calibration was fitted on, so a partial block is refused outright. `GET /models` reports the sentence of the method ACTUALLY served, with the terms substituted into `<terms>`, because hub clients read that sentence.

**Live vault, verified 2026-12-02:**

| key | model | terms | reference blocks |
|---|---|---|---|
| epsa | id49 v1 | `d_train` | 397 |
| chromlogd | id48 v2 | `d_pub + d_train` | 4199 / 4596 |

The hub API and the ADME webapp now return the SAME confidence for the same molecule: max difference 5.6e-17 (epsa) and 1.1e-16 (chromlogd).

**CAUTION — a config KEY change still needs a restart.** `reload_seconds: 30` picks up a newer model VERSION on its own, so a redeploy upgrades the terms live, but flipping `confidence:` does not take effect until `systemctl restart ml-hub-api`.

**Tests:** `tests/test_api_conf_dist.py` (7, always on, public molecules + temp vault: the formula, that the terms change the answer, both degrade paths, the GET /models sentence, null handling, ADME_ML parity). Suite: 99 tests, 10 skipped.
