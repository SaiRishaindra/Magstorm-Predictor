# Models Reference — Data, Features & Statistics

One page per model: what data it trains on, exactly which features it uses, its architecture, and its
current measured statistics (pulled directly from the saved model artifacts, not hand-copied). For design
rationale and how each is wired into `app.py`, see the linked deep-dive doc.

---

## 1. Model B — Short-term Dst Forecaster (+1h / +3h / +6h)

Three interchangeable architectures, selectable in the sidebar. All three share the same data/features.

**Training data:** NASA OMNI2 hourly archive, 1963–present (60 years). **Live data:** NOAA SWPC (4 endpoints:
IMF, plasma, Dst, Kp — resampled to 1h).

**Features (17):** `Bz, Bt, By, speed, density, pressure, Bz_neg, VBs, dp_dt, dDst_dt, hour_sin, hour_cos,
Bz_3h, VBs_6h, speed_3h, Dst, Kp`

**Lookback:** 24 hours per prediction.

| Variant | Architecture | Artifact | Notebook |
|---|---|---|---|
| LSTM (Original) | 2-layer LSTM + attention, 128 hidden units | `data/storm_model.pt` | `storm_prediction_v2.ipynb` |
| Stratified Ensemble | 3× LSTM, routed by current Dst regime (quiet/moderate/intense) | `data/ensemble_model.pt` | `ensemble_model.ipynb` |
| Weighted Ensemble | LSTM + Transformer + TCN, combined via learned per-horizon meta-weights | `data/weighted_ensemble.pt` | `weighted_ensemble.ipynb` |

**Statistics (test set 2020–2026):**

| Variant | Horizon | MAE (nT) | RMSE (nT) | R² | Storm MAE (nT) |
|---|---|---|---|---|---|
| **LSTM** | +1h | 2.8 | 4.7 | 0.948 | 8.4 |
| | +3h | 5.4 | 8.5 | 0.829 | 16.7 |
| | +6h | 7.0 | 11.5 | 0.688 | 25.7 |
| **Stratified Ensemble** | +1h | 3.1 | 5.4 | 0.932 | 10.5 |
| | +3h | 6.2 | 9.9 | 0.767 | 17.5 |
| | +6h | 8.0 | 13.0 | 0.600 | 19.9 |
| **Weighted Ensemble** | +1h | 2.6 | 4.3 | 0.957 | 7.6 |
| | +3h | 5.3 | 8.3 | 0.837 | 12.7 |
| | +6h | 7.0 | 11.4 | 0.692 | 16.1 |

> Storm MAE = MAE on hours where actual Dst < −50 nT only. The plain LSTM has the best +1h/+3h numbers of the
> three; the Weighted Ensemble is competitive across the board and best at +1h/+3h Storm MAE. Precision/Recall/F1
> for the LSTM variant (test set): +1h 88.3%/88.3%/0.883, +3h 79.1%/74.3%/0.766, +6h 70.8%/59.2%/0.645.

Details: `docs/APP.md`.

---

## 2. Model A — Early Warning (+6h / +12h / +24h)

**Training/live data:** same OMNI2/NOAA sources as Model B, but deliberately **excludes Dst and Kp** so it
can warn before a storm shows up in the geomagnetic indices themselves.

**Features (14):** `Bz, Bt, By, speed, density, pressure, Bz_neg, VBs, dp_dt, hour_sin, hour_cos, Bz_3h,
VBs_6h, speed_3h`

**Lookback:** 24 hours. **Architecture:** LSTM (two variants — see below). **Artifacts:**
`data/model_a_classifier.pt` (primary), `data/model_a.pt` (secondary). **Notebook:** `model_a.ipynb`.

**Two output variants, both shown in the UI (Tier 1.3 of the roadmap):**

1. **Classifier (primary, validated)** — predicts P(Dst ≤ −50 nT) per horizon.

   | Horizon | AUC | Precision | Recall | F1 | Base rate |
   |---|---|---|---|---|---|
   | +6h | 0.897 | 14.2% | 68.5% | 0.236 | 3.28% |
   | +12h | 0.837 | 10.9% | 64.0% | 0.186 | 3.28% |
   | +24h | 0.730 | 7.3% | 55.9% | 0.129 | 3.28% |

   Low precision is expected and by design given the ~3% storm base rate and the same
   recall-over-precision philosophy already used in Model B (missing a real storm costs more
   than a false alarm).

2. **Regression (secondary, de-emphasized in the UI)** — predicts the Dst value itself.

   | Horizon | MAE (nT) | RMSE (nT) | R² | Storm MAE (nT) |
   |---|---|---|---|---|
   | +6h | 9.0 | 13.4 | 0.534 | 27.3 |
   | +12h | 10.1 | 15.6 | 0.369 | 26.4 |
   | +24h | 11.5 | 17.8 | 0.179 | 20.3 |

> **Both variants were originally trained on a corrupted OMNI2 parse** (By/Bz/density read the wrong
> columns — the same bug found and fixed across this project). The regression variant's first measured
> R² (0.166 / 0.094 / **−0.053**) looked like a hard ceiling on solar-wind-only Dst regression — it
> wasn't; retraining on corrected data alone brought +24h R² from negative to **+0.179** and +6h from
> 0.166 to **0.534**. The classifier reframe (built on the same corrected data) remains the more
> reliable output — when the two disagree, trust the probability.

---

## 3. CME Outlook Model (multi-day-ahead)

**Training data:** SOHO/LASCO CDAW CME catalog (1996–present, ~42,700 events, filtered to 3,791 halo/partial-halo
candidates). **Live data:** CACTus real-time CME detector (SIDC), mapped onto the CDAW feature shape.
**Labels:** historical Dst from OMNI2 — "storm" = Dst ≤ −50 nT within a physics-scaled transit window.

**Features (15 base, 17 with X-ray toggle):**

`linear_speed, speed_initial, speed_final, speed_20r, accel, width, mpa, transit_estimate_h, is_halo,
is_partial_halo, precond_dst_mean, precond_dst_min, precond_kp_mean, cluster_count_72h,
hours_since_prior_halo` (+ optional `flare_flux, flare_data_available`)

**Architecture:** 3× `GradientBoosting` (classifier for P(storm), regressor for arrival time, regressor for
severity), chronological train/test split. **Artifacts:** `data/cme_model.pkl` (base, default),
`data/cme_model_xray.pkl` (+ GOES X-ray flare feature). **Notebook:** `cme_model.ipynb`.

**Statistics (chronological holdout, 756 test events, 2023-05 to 2026-02):**

| Metric | Base model | + X-ray flare |
|---|---|---|
| Classifier AUC | 0.609 | 0.609 |
| Brier score | 0.180 (naive: 0.189) | 0.180 |
| Arrival time MAE | 13.3h (naive `1AU/speed`: 17.2h) | 13.4h |
| Severity MAE | 42.0 nT (naive mean: 45.0 nT) | **40.9 nT** |

> The weakest model of the four by a clear margin — expected, since coronagraph imagery cannot see a CME's
> internal magnetic field orientation (Bz), the dominant driver of geoeffectiveness. AUC ~0.61 means real,
> non-trivial skill over random guessing but not reliable per-event prediction. X-ray flare data gives a small
> severity-only improvement, no probability-accuracy gain — off by default in the app.

Details: `docs/CME_OUTLOOK.md`, `docs/CME_XRAY_FLARE.md`.

---

## 4. Main-Phase Intensity & Duration Model

Fires the moment a storm's main phase begins — a fresh downward Dst crossing into storm (≤ −30 nT, having
been quiet ≥ −20 nT for the prior 6h) — and predicts how deep it will get and how long until it bottoms out.

**Training data:** NASA OMNI2 hourly, corrected column indices. **Labels:** forward search from onset for the
Dst minimum, **truncated at the next detected onset** (fixed from a flat 120h cap — see below).

**Features (19):**

| Group | Features |
|---|---|
| Onset depth/rate | `onset_dst`, `onset_drop_rate` |
| Shock kinematics | `onset_pressure_jump`, `onset_speed`, `onset_bz`, `onset_by`, `onset_density`, `onset_bt` |
| Activity at onset | `onset_ae`, `onset_kp` |
| Solar-cycle phase | `onset_f107` |
| Coupling | `onset_newell` |
| Preconditioning (48h pre-onset) | `precond_dst_mean`, `precond_dst_min`, `precond_kp_mean`, `precond_ae_max` |
| Post-onset persistence (1–3h after onset) | `fh_mean_ey`, `fh_integrated_ey`, `fh_min_bz` |

**Architecture:** 2-stage stratified, 7× `GradientBoosting` — a 3-way severity classifier (`minor_moderate`
{G1,G2}, `strong` {G3}, `severe_extreme` {G4,G5}), routing to one of three specialist intensity/duration
regressor pairs. Chronological 80/20 split. **Artifact:** `data/main_phase_model.pkl`. **Notebook:**
`main_phase.ipynb`.

**Statistics (chronological holdout, 552 test events, 2016-08 to 2026-05; 95% CIs bootstrapped, 1,000 resamples):**

| Metric | Value | 95% CI | Naive baseline |
|---|---|---|---|
| Severity classifier AUC (one-vs-rest macro) | **0.938** | [0.895, 0.977] | 0.5 |
| Severity classifier accuracy | **95.5%** | [93.8%, 97.1%] | — |
| Intensity MAE | **10.4 nT** | [8.8, 12.0] nT | 20.6 nT (always predict the mean) |
| Duration MAE | **5.1 h** | [4.7, 5.5] h | 5.9 h (always predict the mean) |

**Per-group breakdown — the blended intensity MAE hides a lot:**

| Group | Test n | Intensity MAE |
|---|---|---|
| minor_moderate (G1/G2) | 521 | 7.1 nT |
| strong (G3) | 25 | 52.9 nT |
| severe_extreme (G4/G5) | 6 | 121.5 nT |

> The sharpest of the four models overall — expected, since it scores an already-happening storm rather than
> forecasting a remote future event. But the 10.4 nT headline is driven almost entirely by the 521 easy
> `minor_moderate` test events; on the rare severe storms that matter most operationally, error is 50–120 nT.
> These numbers reflect a fix to a duration-labeling bug (the original 120h-cap search window let ~91% of
> long-duration events pick up an unrelated later storm), 6 features added after an empirical ablation study,
> and splitting the severity classifier from 2 groups into 3 (isolating G3 from the rarer G4/G5 tail). A
> head-to-head benchmark of GBM/XGBoost/LightGBM/RandomForest/HistGB and ensembles of all five found every
> alternative landed inside the bootstrap noise band — model family is not the current bottleneck. Full
> writeup: `docs/MAIN_PHASE.md`.

Details: `docs/MAIN_PHASE.md`.

### Companion: Recovery-Phase Model

Fires once a storm's peak is *observed* (not predicted) and estimates hours until Dst climbs back to quiet
(≥ −20 nT) — the third leg of the storm lifecycle (onset → peak was already covered). Single
`GradientBoostingRegressor`, 8 features (peak depth, time-to-peak, onset Kp/f10.7/AE, severity, and a 1–4h
post-*peak* Bz/speed window). **Artifact:** `data/recovery_model.pkl`. **Notebook:** `main_phase.ipynb` §12.

**Statistics** (534 test events): recovery-duration MAE **8.5h** vs naive mean-prediction **16.3h** — genuine,
non-trivial improvement. Dominated by `peak_dst` (0.76 importance) and `post_peak_speed_mean` (0.09) — deeper
storms and sustained high-speed wind after the peak both prolong recovery, matching known physics.

---

## Quick-reference table

| Model | Predicts | Data | # Features | Key metric |
|---|---|---|---|---|
| Model B (LSTM) | Dst at +1h/+3h/+6h | OMNI2 + NOAA live | 17 | R² 0.948 @ +1h |
| Model A | Dst at +6h/+12h/+24h (no Dst/Kp input) | OMNI2 + NOAA live | 14 | R² 0.166 @ +6h |
| CME Outlook | P(storm), arrival time, severity, days ahead | LASCO CDAW + CACTus live | 15 (17 w/ X-ray) | AUC 0.609 |
| Main-Phase | Severity, intensity, duration at storm onset | OMNI2 | 19 | AUC 0.938, intensity MAE 10.4 nT |

Numbers on this page are read directly from the saved model artifacts (`data/*.pt`, `data/*.pkl`) at the time
of writing — regenerate by loading each artifact's `accuracy`/`metrics` dict if a model is retrained.
