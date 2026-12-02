# ML_Hub_API: delivery report

2026-10-26 · for the hub owner (fchevillard) and the hub's Claude Code · from gtamo (MLTrail)

Answer to the spec `ADME_ML/docs/2026-10-21_ml-hub-api.md`. The API is built and tested on bizon.

**Update 2026-11-23: the service runs.** The unit is installed and enabled, and the API answers on
`http://127.0.0.1:8060`. I repeated the checks of section 3 against the running service, with the same
results: `GET /models` 15 ms, 1,000 molecules 21.9 s, the repeat byte-identical, `/models` 0.070 s at
most during that request, and no structure in the journal. The model versions in section 2 are
unchanged. One check is still open: `sudo systemctl restart ml-hub-api` (section 4, step 2).
You can now write the hub-side client.

**Update 2026-12-02: 13 keys, and `px_activity` is gone.** Three changes, all in `api.models`:

1. **`epsa` (new).** A deployed random forest for ePSA reached the vault today (id 49, H237 features,
   397 training rows, CV R2 0.908, RMSE 7.6 A^2, identity transform). It is a regression model in A^2
   with the same `conf_recal` confidence as the other ADME keys; the model carries its own calibration,
   so the entry needs no second model.
2. **`px_activity` -> `px_whispers`.** The same model (id 19), under its project name. **CAUTION: the
   key `px_activity` no longer answers.** Use `POST /models/px_whispers/predict`.
3. **`px_music` (id 18) and `px_high` (id 47), new.** The two other Px classifiers. Each one gives
   P(positive class) and the `vote_margin` confidence, as `px_whispers` does. The three cover
   different cohorts: see `positive_class` in the table of section 2.

**A fourth change, the same day: `POST /reload`.** The API now follows the registry. It stats
`registry.json` every 30 s, and loads a model again when the vault gives its id a newer version — no
restart, and no request waits for the load. `POST /reload` does it at once and answers the keys it
loaded with their versions. So a retrain reaches the hub by itself, and the `version` string of
`GET /models` is the record of which model answered. A new KEY still needs a restart.

I checked all 4 entries outside the service: two public molecules score, and a SMILES that RDKit
cannot read gives null on both keys. The service answers with the new keys after
`sudo systemctl restart ml-hub-api`. The other 9 keys keep their models, their versions and their
contract.

## 1. Base URL and contract

- Base URL: `http://127.0.0.1:8060` on bizon. It binds 127.0.0.1 only.
- `GET /models` and `POST /models/{key}/predict`, exactly as the spec describes.
- Code: `mltrail/api.py` in the MLTrail repo (`/home/gtamo/MLTrail`). Unit file: `ml-hub-api.service`.

## 2. `GET /models` (2026-10-26, rows added 2026-12-02)

The `confidence` sentences are shortened here; the API returns them in full.

| key | name | unit | kind | positive_class | version |
|---|---|---|---|---|---|
| solubility | Solubility | uM | regression | null | id32 v2 (20260924_141207) + id20 v2 (20260924_084055) |
| logd | logD7.4 | "" | regression | null | id31 v2 (20260924_141216) + id21 v2 (20260924_084116) |
| hlm | HLM CLint | uL/min/mg | regression | null | id28 v2 (20260924_141244) + id22 v2 (20260924_092843) |
| mlm | MLM CLint | uL/min/mg | regression | null | id29 v2 (20260924_141254) + id23 v2 (20260924_101602) |
| rlm | RLM CLint | uL/min/mg | regression | null | id30 v2 (20260924_141302) + id24 v2 (20260924_111446) |
| caco2 | Caco-2 Papp A-B | 1e-6 cm/s | regression | null | id33 v2 (20260924_141310) + id25 v2 (20260924_122233) |
| mdck | MDCK-MDR1 Papp A-B | 1e-6 cm/s | regression | null | id34 v2 (20260924_141225) + id26 v2 (20260924_130814) |
| mdck_inh | MDCK-MDR1 Papp A-B + P-gp inhibitor | 1e-6 cm/s | regression | null | id46 v1 (20260924_141235) + id36 v2 (20260924_130817) |
| ppb | PPB fraction unbound | % | regression | null | id27 v2 (20260924_130837) |
| epsa | ePSA | A^2 | regression | null | id49 v1 (20261202_055538) · added 2026-12-02 |
| px_whispers | Px_whispers | "" | classification | 1 <= ndown <= 12 | id19 v1 (20260818_103232) · was `px_activity` |
| px_music | Px_music | "" | classification | ndown > 0 | id18 v1 (20260818_103023) · added 2026-12-02 |
| px_high | Px_high | "" | classification | ndown > 25 | id47 v1 (20261103_074746) · added 2026-12-02 |

`confidence`:
- the 10 ADME keys: "exp(-max(0, a + b*std) / rmse_cv), where std is the spread of the endpoint's
  random-forest trees and a, b, rmse_cv come from cross-validation residuals"
- the 3 Px keys: "|2p - 1|, the vote margin of the random forest: 0 when the trees split evenly,
  1 when they all agree"

## 3. "Done when" results (bizon, 2026-10-26)

I started the API with the unit's own `ExecStart` command, as user gtamo, with `OMP_NUM_THREADS=64`.
For the timing, I used 1,000 public molecules: the largest of RDKit's NCI example set (median 26 heavy atoms).

| check | result |
|---|---|
| `GET /models`: 10 entries, each with the 7 keys | pass, 3 ms |
| the spec's mixed batch (3 molecules), for each of the 10 keys | pass: 200, order and ids kept, numbers on row 1, `null` on rows 2-3 |
| unknown key / `[]` / `{"mol_id":"x"}` | 404 `{"detail": "unknown model: nope"}` / 200 `[]` / 422 |
| a numeric `mol_id` / 1,001 molecules | 422 / 413 |
| parity: 20 molecules, every model, against MLTrail's own `predict()` | pass, difference < 1e-6, the same null rows |
| 1,000 molecules on one model | 20.7 s to 21.9 s for each of the 10 models (limit 60 s) |
| the same 1,000-molecule request twice | byte-identical, no `NaN`, no `Infinity` |
| `GET /models` during a 1,000-molecule request | 42 calls, slowest 0.098 s (limit 2 s) |
| two 1,000-molecule requests at the same time | both byte-identical to the answers one at a time; 42.8 s together |
| `OMP_NUM_THREADS=64` in the running process | pass (manual start); check it again under systemd (section 4) |
| no structure in the log | 0 of 979 SMILES and 0 of 1,000 mol_ids in the log; one line per request: `mltrail.api hlm n=1000 null=0 21.9s` |
| `systemctl restart` | not done: it needs sudo (section 4) |
| ML_hub still works | MLTrail's 76 unit tests pass; `predict()` gives the API's numbers |

## 4. What you must do

1. Install and start the unit:
   ```bash
   sudo cp /home/gtamo/MLTrail/ml-hub-api.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now ml-hub-api
   ```
2. After approximately 15 s, check it:
   ```bash
   curl -s http://127.0.0.1:8060/models
   tr '\0' '\n' < /proc/$(systemctl show -p MainPID --value ml-hub-api)/environ | grep OMP
   sudo systemctl restart ml-hub-api   # then the curl again, after approximately 15 s
   ```
3. Write the hub-side client and config. I did not edit the hub repo.

## 5. Deviations and choices

Deviations from the spec:
1. **Repository.** The API is inside the MLTrail repo (`mltrail/api.py`), not in a separate
   `ML_Hub_API` repo (spec step 1). The user decided this. "ML_hub" in the spec means MLTrail.
   The API calls MLTrail's own prediction code (`load_predictor` + `predict_frame`), so the two
   cannot drift.
2. **Process and env.** The API runs in MLTrail's conda env `ML`. The chemprop models run in a child
   process in the `chemprop` env (chemprop is not in `ML`). The API starts this process, which loads
   each chemprop model once. It runs on the CPU, so the GPU is not used.

Choices where the spec is silent:
1. **Models.** The 9 ADME endpoints and Px id 19, with the same models as the ADME webapp: the value
   comes from chemprop for 8 endpoints and from the random forest for ppb. The confidence comes
   from the random forest of each endpoint.
2. **Units.** Raw units: the API inverts the transform that each model stores (log10, or logit for ppb).
3. **Standardisation.** MLTrail does no standardisation. The API gives `mol_smi` unchanged to the
   featurizer (RDKit), as MLTrail does.
4. **Null rows.** A SMILES that RDKit cannot read, an empty SMILES, or a molecule whose descriptors
   fail gets `null` on both keys.
5. **`version`.** The MLTrail id, version and date of each model that gives a number. A retrain adds
   a version, and an overwrite changes the date, so the string changes in both cases.
6. **Model load.** The API loads every model at start (approximately 15 s). During that time, the
   port does not answer. After a retrain, restart the service to load the new version. A model that
   does not load is left out of `/models`, and its key answers 503.
7. **Concurrency.** One lock serialises the predictions, so a second request waits for the first.
8. **Errors.** 500 `{"detail": "prediction failed: <reason>"}`. If the chemprop process stops, the 8
   chemprop keys answer 500 until a restart.
9. **No UI.** `/docs` and `/openapi.json` are off.
10. **Memory.** The API process uses 5.1 GB of RAM and the chemprop process 1.0 GB. No GPU.

## 6. Known limits of the confidence

- **rlm:** its calibration slope is negative (`recal_b` = -1.342, fitted on 39 compounds), so its
  confidence rises when the trees disagree. The user decided to return it as it is.
- **solubility, logd, mlm, ppb:** their calibration intercept is negative, so a molecule with a very
  small tree spread gets exactly 1.0.
- **px_whispers, px_music, px_high:** `|2p - 1|` comes from p only, so this slider adds no
  information that the value slider does not give.
- **epsa:** the model also carries a richer confidence fit (`conf_terms`, `conf_coefs`: the tree
  spread plus the distance to the training rows). The API uses the `recal_a + recal_b*std` line, as it
  does for every other key, so its number differs from an app that reads `conf_coefs`.
- The value of 8 endpoints comes from chemprop, but the confidence comes from the random forest of
  the same endpoint, as in the ADME webapp.
