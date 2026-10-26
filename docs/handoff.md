# Handoff: build ML_Hub_API inside MLTrail

2026-10-22 · from the ADME_ML Claude session · for the Claude Code agent in `/home/gtamo/MLTrail`

## 1. The task

Build the prediction API that this spec describes:
`/home/gtamo/ADME_ML/docs/2026-10-21_ml-hub-api.md`. The hub owner (fchevillard) wrote it.
Every MUST in it is required.

- "ML_hub" in the spec means **MLTrail**. The user confirmed this on 2026-10-22.
- The user decided to build the API **inside the MLTrail repo**. Spec step 1 asks for a separate
  repo. Write this deviation in the final report to the hub owner.
- The user wants a general server: any web service on bizon can call `GET /models` and
  `POST /models/{key}/predict`. The hub is the first client.

Read the spec first, then this file, then `CLAUDE.md` and `wiki/wiki.md`. Ask the user the open
decisions in section 4 before you write code.

## 2. Facts (checked 2026-10-22)

### Machine and env

- This machine is bizon: 192.168.146.108, 256 cores, 1 RTX A6000 (48 GB).
- Port 8060 is free. Port 8001 is the hub. The hub's unit file is
  `/etc/systemd/system/serac-chemistry-services.service`. Copy its layout.
- Env `ML` (python 3.12) has fastapi 0.141.1, uvicorn 0.52.4, pydantic 2.13.4, scikit-learn 1.8.0,
  rdkit 2025.09.3 and descriptastorus 2.7.0.3. `mltrail` is installed editable from this repo.
- Env `ML` does NOT have `httpx` (so `fastapi.testclient` does not work) or `chemprop`. Do not
  install a package without the user's approval.
- Test baseline: `PYTHONPATH=/home/gtamo/MLTrail python -m unittest discover -s tests` gives
  53 tests OK in 1.1 s.

### The vault: `/data2/MLTrail_vault`, 23 models

| ids | what | framework | features |
|---|---|---|---|
| 1, 4, 6, 18, 19 | Px_activity classifiers | sklearn | H236 (1, 4, 6), H237 (18, 19) |
| 20-27, 36 | ADME RF regressors: solubility 20, logd 21, hlm 22, mlm 23, rlm 24, caco2 25, mdck 26, ppb 27, mdck_inh 36 | sklearn | H237 |
| 28-35, 46 | ADME chemprop regressors: hlm 28, mlm 29, rlm 30, logd 31, solubility 32, caco2 33, mdck 34, ppb 35, mdck_inh 46 | chemprop | smiles+DS |

The ADME webapp (`/home/gtamo/ADME_ML/webapp/app.py`) uses the RF models for the confidence of
all 9 endpoints, chemprop for the value of 8 endpoints (all except ppb), and Px id 19 as an extra
column.

### Gaps between MLTrail today and the spec

1. **Model reload (MUST 11).** `mltrail.predict.predict()` calls `load_model()`, which runs
   `joblib.load`, on every call. The API must load each model once.
2. **chemprop (MUST 8, 11).** `backends.chemprop_predict` starts the chemprop CLI on every call,
   so it loads the model again each time. It also sends SMILES only, but the ADME chemprop models
   need the DS_ descriptor columns that `<model_path>/deploy_meta.json` lists (`descriptor_cols`).
   So MLTrail cannot predict ids 28-35 and 46 correctly today. For this reason the ADME webapp has
   its own chemprop path (`_discover_cp_values`, and the chemprop stage in `_predict_iter`).
3. **Units (MUST 4).** The ADME models predict in a transformed space, but the registry `unit`
   field gives the raw unit. So `predict()` returns log10(uM) under the label "uM".

   | transform | endpoints | inverse (`ADME_ML/webapp/app.py:81-85`) |
   |---|---|---|
   | log10 | solubility, hlm, mlm, rlm, caco2, mdck, mdck_inh | `10**a` |
   | identity | logd | `a` |
   | logit_pct | ppb | `100 / (1 + 10**(-a))` |

   The transform of each endpoint is in `/home/gtamo/ADME_ML/config/config.yaml`
   (`ADME_ENDPOINTS.<ep>.transform`) and in each chemprop `deploy_meta.json` (`transform`). The
   registry has no transform field.
4. **Confidence (MUST 3, 6).** MLTrail returns no confidence. Each ADME RF bundle is a dict
   `{model, feature_cols, calibration, ...}`, and `calibration` holds `rmse_cv`, `recal_a` and
   `recal_b`. The webapp computes:
   - `std`, the spread of the trees (numpy, ddof 0):
     `np.stack([t.predict(X) for t in model.estimators_]).std(axis=0)` (`app.py:354-356`);
   - `conf_recal = exp(-clip(recal_a + recal_b*std, 0) / rmse_cv)` (`_confidence`, `app.py:256-264`).

   Known defects (ADME_ML `wiki/wiki.md`, "Audit of the deployed calibrations (2026-10-20)"):
   - rlm (id 24) has `recal_b = -1.342`, so its confidence rises when the trees disagree. It is
     unvalidated (39 calibration compounds).
   - solubility, logd, mlm and ppb have `recal_a < 0`. A compound with a very small tree spread
     gets exactly 1.0 (9.3%, 0%, 3.0% and 0% of the CV compounds).
5. **Logs (MUST 12).** RDKit writes each bad SMILES to stderr
   (`SMILES Parse Error: Failed parsing SMILES '<smiles>'`). Under systemd, stderr goes to the
   journal, so a structure gets logged. Disable the RDKit log in the API process
   (`RDLogger.DisableLog('rdApp.*')`). Add a test that no SMILES reaches the log. Check the
   descriptastorus output too.

### Facts that already match the spec

- MLTrail does no SMILES standardization. `read_dataset` on a DataFrame only applies
  `astype(str)`, and the featurizers parse with RDKit. So "standardise exactly as ML_hub does"
  (MUST 8) means: give `mol_smi` unchanged to the same featurizer.
- `h236` and `h237` drop the rows for `not_a_smiles`, `""` and `"   "`, so `predict()` gives
  null for them (MUST 5). `Chem.MolFromSmiles('')` returns a molecule with 0 atoms, not `None`,
  but the featurizers drop it. Keep a test for it.
- Classification: `_format_predictions` returns `predict_proba[:, 1]` for a binary model. The
  webapp uses `argmax(model.classes_)`. For 0/1 labels, both give the same column. The webapp
  label for id 19 is "P(1 <= n_down <= 12)".
- Speed: `h237` (serial) featurizes 1,000 molecules in about 20 s (public molecules,
  `OMP_NUM_THREADS=64`). A 200-tree RF adds little, so the 60 s target holds for the sklearn
  models. The start time of the chemprop CLI is not measured.

## 3. User decisions (2026-10-22)

- The API lives in the MLTrail repo.
- Any web service on bizon can call it. It binds 127.0.0.1 only, as the spec says. A caller on
  another host needs network access and auth. Agree that with the hub owner first (spec step 4).

## 4. Open decisions: ask the user before you build

1. **Which models go in `/models`?** Only models that are ready for chemists (spec).
   Recommendation: the 9 ADME endpoints and Px id 19. Leave out Px ids 1, 4, 6 and 18. They are
   older, and the webapp does not use them.
2. **RF or chemprop for the ADME values?** r2 (squared Pearson) of the augmented arm, 2026-09-23,
   from the ADME config `webapp.value_model`:

   | endpoint | chemprop | RF |
   |---|---|---|
   | solubility | 0.707 | 0.704 |
   | logd | 0.798 | 0.792 |
   | hlm | 0.635 | 0.493 |
   | mlm | 0.671 | 0.558 |
   | rlm | 0.537 | 0.303 |
   | mdck | 0.456 | 0.357 |
   | mdck_inh | 0.693 | 0.669 |
   | caco2 | 0.669 | 0.539 |
   | ppb | 0.146 | 0.481 |

   Recommendation: phase 1 serves the RF models (in-process, with confidence). Phase 2 adds
   chemprop after gap 2 is fixed, with a chemprop process that stays alive and keeps each model
   loaded (MUST 11). The other option is the mix that the webapp uses (chemprop value, RF
   confidence). It needs the same chemprop fix.
3. **Units.**
   - (a) Return the transformed values with true units, for example "log10(uM)". This gives exact
     parity with `predict()`, but the ppb unit is hard to read.
   - (b) Return raw units (uM, % unbound), as the webapp shows. The inverse transform must then
     be shared MLTrail code, so that the API and MLTrail cannot drift.

   Recommendation: (b).
4. **Confidence.** Recommendation: move `conf_recal` into MLTrail as a shared function, and return
   it for the RF models. Ask what to do for rlm: return its inverted value, or `null` until its
   calibration is fixed.
5. **The `version` field.** Recommendation: MLTrail's version number and the date of the latest
   version, for example `"v2 (20260924_084055)"`. A retrain adds a version, so the string changes.

## 5. Suggested design

Keep it small. Follow `CLAUDE.md` and `/home/gtamo/Simplify/rules.md`.

- **Split `predict()`** into a load step and a predict step.
  - `load_predictor(entry, config)` loads the model once. It returns the model, `feature_cols`
    and the bundle extras (for example `calibration`).
  - `predict_frame(entry, loaded, df)` featurizes, aligns and predicts.
  - `predict()` calls both, so its output does not change. The 53 tests must still pass.
  - The API calls `load_predictor` at startup and `predict_frame` for each request. Both run the
    same code, so parity holds by construction.
- **Config over code.** Add an `api:` section to `config/config.yaml`: host, port,
  `max_batch: 1000`, and one entry per model (`key`, `model_id`, `name`, `unit`, `positive_class`,
  `confidence`). Derive `kind` from `model_type`.
- **`mltrail/api.py`**
  - A FastAPI app. The `lifespan` handler loads every listed model.
  - `GET /models` reads from memory only, so it answers in < 2 s while a prediction runs.
  - `POST /models/{key}/predict` is a plain `def`, so it runs in the thread pool.
  - Request model: pydantic, `mol_id: str`, `mol_smi: str`, `extra='allow'` (to echo other keys).
    Pydantic v2 does not change an int into a str, so a numeric `mol_id` gives 422.
  - Regression: `ppty_predicted` comes from the `prediction` column. Classification: it comes
    from the `probability` column.
  - Return 404 for an unknown key, 413 above `max_batch`, and 503 for a model that did not load.
    Leave a model that did not load out of `/models`.
  - Put one lock around the prediction call (MUST 13). `/models` does not take the lock.
  - Change numpy values to `float`. Change NaN and ±inf to `null` (MUST 7).
  - Log one line per request: key, number of molecules, number of nulls, seconds. Never log a
    SMILES or a `mol_id`.
- **Tests** (unittest, no httpx)
  - Start uvicorn in a thread on a free port, and call it with `urllib.request`.
  - Use public SMILES only: paracetamol, aspirin, caffeine, `CCO`.
  - Cover the contract: order, echo of keys, null rows, 404, 413, 422, `[]`, no NaN in the
    response, and two requests at the same time.
  - Add a parity test on the real vault: for 20 public molecules, the API gives the same numbers
    as the shared MLTrail code (difference < 1e-6).
- **Unit file `ml-hub-api.service`**
  - `User=gtamo` and `WorkingDirectory=/home/gtamo/MLTrail`.
  - `Environment=OMP_NUM_THREADS=64`.
  - `ExecStart=/home/gtamo/miniconda3/envs/ML/bin/uvicorn mltrail.api:app --host 127.0.0.1 --port 8060 --workers 1`.
  - `Restart=on-failure` and `RestartSec=3`.
  - The install needs sudo. Give the file to the user, who gives it to the hub owner.

## 6. Steps

1. Ask the user the open decisions in section 4.
2. Split `predict()`. Run the 53 tests.
3. Add the shared confidence and the inverse transform, if the user chooses them.
4. Add the `api:` config and `mltrail/api.py`.
5. Write the tests.
6. Run every "Done when" check of the spec on bizon.
7. Write `ml-hub-api.service`.
8. Write the final report for the hub owner: the base URL, the `GET /models` output, and the
   deviations (the repo location, and the choices from section 4).
9. Update `README.md` and `wiki/wiki.md`.

## 7. Limits

- Do not edit `/home/gtamo/ADME_ML` or the hub repo. After MLTrail has the shared confidence and
  transform functions, the ADME_ML session will switch its webapp to them, so the two cannot drift.
- Do not retrain or change a model in the vault.
- Do not read training sets or other files with structures. The API gets structures from the hub.
  Never print, log or store them.
- The API loads the models only at startup. After a retrain adds a model version, restart the
  service.
