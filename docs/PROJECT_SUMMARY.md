# Project Summary — Geomagnetic Storm Predictor 🛰

A single-page reference for everything the project currently does: datasets, every model, what each predicts, and
how they fit into the live app (`app.py`). Each model has its own deep-dive doc linked below — this page is the map.

---

## Datasets

| Dataset | Source | Coverage | Used for |
|---|---|---|---|
| **OMNI2 hourly** (`data/omni2_all_years.dat.txt`, 184 MB, not in git) | NASA/GSFC SPDF | 1963–present, hourly | Training every model — Dst, Kp, AE, IMF (Bz/By/Bt), solar wind speed/density/pressure, f10.7 flux |
| **SILSO monthly sunspot number** (`data/SN_m_tot_V2.0.txt`) | Royal Observatory of Belgium | 1749–present | Gleissberg solar-cycle notebook only |
| **LASCO CME catalog** (`data/cme_catalog_labeled.csv`) | CDAW/SOHO LASCO | 1996–present | Training the CME outlook model |
| **GOES X-ray flares** (`data/goes_flares_1996_2016.csv`) | NOAA GOES | 1996–2016 | Optional feature for the CME model |
| **CODE IONEX TEC maps** (`data/ionex_cache/`) | University of Bern (CODE) | 1999–present | Investigated for the main-phase model in `tec_investigation.ipynb`, **not used in the final model** (see [Main-Phase model](#3-main-phase-intensity--duration-model)) |
| **NOAA SWPC live feeds** | `services.swpc.noaa.gov` (JSON) | real-time | All live inference in `app.py` — Dst, propagated solar wind (Bz/By/Bt/speed/density), f10.7, GOES X-ray flares |

**Known data-source correction:** `app.py`'s own historical OMNI2 parser (Storm Replay tab) has several column
indices wrong (`By`/`Bz`/`Kp`/`density` misread) — verified against NASA's format doc. The newer training pipelines
(CME, main-phase) use the corrected indices; **the Storm Replay parser itself is not yet fixed** (open item, flagged
in `docs/MAIN_PHASE.md`).

---

## Models

### 1. Model B — Short-term Dst forecaster (+1h / +3h / +6h)

The core model. Three interchangeable architectures, selectable in the sidebar:

| Variant | Architecture | Notebook | Artifact |
|---|---|---|---|
| **LSTM (Original)** | 2-layer LSTM + attention, 128 hidden units | `storm_prediction_v2.ipynb` | `data/storm_model.pt` |
| **Stratified Ensemble** | 3× LSTM, routed by current Dst regime (quiet/moderate/intense) | `ensemble_model.ipynb` | `data/ensemble_model.pt` |
| **Weighted Ensemble** | LSTM + Transformer + TCN combined via learned per-horizon meta-weights | `weighted_ensemble.ipynb` | `data/weighted_ensemble.pt` |

**Input:** 24h × 17 engineered features (Bz, Bt, By, speed, density, pressure, `Bz_neg`, `VBs` coupling, `dp_dt`,
`dDst_dt`, `hour_sin/cos`, rolling means, Dst, Kp).

**Accuracy (LSTM, test set 2020–2026):**

| Horizon | MAE | RMSE | R² | Storm MAE |
|---|---|---|---|---|
| +1h | 2.8 nT | 4.7 nT | 0.948 | 8.4 nT |
| +3h | 5.4 nT | 8.5 nT | 0.829 | 16.7 nT |
| +6h | 7.0 nT | 11.5 nT | 0.688 | 25.7 nT |

Details: `docs/APP.md`.

### 2. Model A — Early Warning (+6h / +12h / +24h)

Solar-wind-only model (no Dst/Kp inputs) so it can warn *before* the storm shows up in the geomagnetic indices.
Notebook: `model_a.ipynb`. Artifact: `data/model_a.pt`. Runs alongside Model B; the app cross-checks their +6h
forecasts and flags agreement/disagreement.

### 3. CME Outlook model (multi-day-ahead)

Predicts, for a detected Earth-directed CME, its **arrival time** and **expected severity** days in advance —
independent of Model A/B, using the LASCO coronagraph catalog rather than in-situ solar wind data.

- Notebook: `cme_model.ipynb` · Artifacts: `data/cme_model.pkl`, `data/cme_model_xray.pkl`
- Optional feature: GOES X-ray flare association — toggle in the sidebar. Tested improvement is small
  (~42.0 → 40.9 nT severity MAE) and off by default.
- Details: `docs/CME_OUTLOOK.md`, `docs/CME_XRAY_FLARE.md`

### 4. Main-Phase Intensity & Duration model

Fires the moment a storm's main phase actually **begins** (a fresh downward Dst crossing into storm, not a
recovery-phase bounce) and predicts how deep it will get and how long until it bottoms out.

- Notebook: `main_phase.ipynb` · Artifact: `data/main_phase_model.pkl`
- **Two-stage stratified architecture** (7 sub-models, all `GradientBoosting`):
  1. Severity classifier — 3-way: {G1,G2} minor/moderate vs {G3} strong vs {G4,G5} severe/extreme
  2. Three specialist regressor pairs (intensity + duration), one per severity group, routed by the classifier's
     *prediction* (true severity isn't known yet)
- **19 features**: onset depth/rate, shock kinematics (pressure jump, speed, Bz, By, density, Bt), AE, Kp, f10.7
  solar flux, Newell coupling, 48h pre-onset conditioning (Dst mean/min, Kp mean, AE max), and a 1–3h post-onset
  Bz-persistence window — added after an ablation study, the single strongest addition
- **Accuracy** (chronological holdout, 552 events 2016–2026): classifier AUC 0.938 (one-vs-rest macro) / accuracy
  95.5%, intensity MAE 10.4 nT, duration MAE 5.1h — both well ahead of naive baselines. A **duration-labeling bug**
  was found and fixed along the way: ~91% of long-duration events were contaminated by a later, unrelated storm
  caught inside the label's 120h forward-search window, inflating duration MAE from a true ~5h to ~27h — see
  `docs/MAIN_PHASE.md`.
- **TEC was investigated and dropped**: ionospheric Total Electron Content from CODE IONEX maps gave a real
  classifier AUC bump (0.823 → 0.862) but no improvement to intensity/duration MAE — the metrics users actually
  see. Reproducible pipeline + predicted-vs-observed examples in `tec_investigation.ipynb`; writeup in
  `docs/MAIN_PHASE.md`.
- **Guardrails**: the displayed live estimate can never be shallower than the deepest Dst already observed since
  onset; once the storm has clearly peaked and started recovering, the banner switches to the **observed** value
  and shows the model's original onset-time prediction alongside it for comparison.
- Details: `docs/MAIN_PHASE.md`

### 5. Gleissberg solar-cycle model (standalone, not in the live app)

SSA (Singular Spectrum Analysis) decomposition of 270 years of monthly sunspot numbers, forecasting the solar
cycle envelope out to 2080. Notebook: `gleissberg_cycle.ipynb`. Combined with the storm predictor in
`magstorm_prediction.ipynb`.

---

## The Live App (`app.py`)

**Tab 1 — Live Dashboard:**
- Storm Alert Banner: Model B's worst-case forecast + probability of storm, plus the CME outlook line and the
  main-phase outlook line when applicable
- Model A early-warning banner (independent, solar-wind-only)
- Current conditions (Dst, Bz, speed, density, VBs)
- Model B forecast cards (+1h/+3h/+6h) with storm-severity badges and probability bars
- Solar wind & forecast charts (Dst, Bz, speed, VBs)
- Model accuracy tables per horizon
- NOAA G-scale reference table

**Tab 2 — Storm Replay:** animated hour-by-hour playback of 8 historical storms (Aug 2011, Halloween 2003, St.
Patrick's Day 2015, Sept 2017, Aug 2018, Nov 2017, May 2024 Carrington-class, June 2026), forecast vs actual, with
per-storm MAE against the currently-selected model's typical accuracy.

**Record-keeping:** `records/{date}.json` — append-only daily log of CME outlook (both variants) and main-phase
predictions with timestamps, written only when something is actually occurring (no "quiet" noise), so predictions
can be validated against real outcomes later.

---

## Documentation Index

| Doc | Covers |
|---|---|
| `README.md` | Setup, dataset downloads, run order, Model B architecture/accuracy |
| `docs/APP.md` | Streamlit app internals |
| `docs/CME_OUTLOOK.md` | CME outlook model — architecture, training, evaluation |
| `docs/CME_XRAY_FLARE.md` | X-ray flare feature toggle — evaluation |
| `docs/MAIN_PHASE.md` | Main-phase model — full design doc, onset-detection bug history, TEC investigation summary |
| `tec_investigation.ipynb` | Full TEC investigation pipeline — fetch, parse, merge, train with/without TEC, predicted-vs-observed examples |
| `docs/PROGRESS.md` | Original notebook run order (Model B / Gleissberg lineage — predates CME/main-phase work) |
| `docs/PROJECT_SUMMARY.md` | This file — the map of everything |
