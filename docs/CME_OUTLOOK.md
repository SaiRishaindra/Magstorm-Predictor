# CME Multi-Day Outlook — Design Notes 🛰

How the "🛰️ CME outlook" line in the Storm Alert Banner works: what it predicts, where the data comes from, how the model was trained, and — importantly — what it can't do.

---

## Table of Contents

- [Why This Exists](#why-this-exists)
- [What It Predicts (and What It Doesn't)](#what-it-predicts-and-what-it-doesnt)
- [Data Sources](#data-sources)
  - [Training: SOHO/LASCO CDAW Catalog](#training-soholasco-cdaw-catalog)
  - [Live: CACTus Real-Time Detector](#live-cactus-real-time-detector)
  - [Why Not DONKI?](#why-not-donki)
- [Labeling Methodology](#labeling-methodology)
- [Features](#features)
- [Model](#model)
- [Evaluation](#evaluation)
- [CACTus → CDAW Field Mapping (Known Approximation)](#cactus--cdaw-field-mapping-known-approximation)
- [How It's Wired Into the App](#how-its-wired-into-the-app)
- [Known Limitations](#known-limitations)
- [Retraining](#retraining)

---

## Why This Exists

The main Dst forecast (Model B, +1h/+3h/+6h) and Model A (+6h/+12h/+24h) both run on **real-time solar wind measured at L1** (Bz, speed, density from DSCOVR/ACE). L1 is ~1.5 million km from Earth, so solar wind takes roughly 15–60 minutes to arrive — those models physically cannot see a storm that's still days away, no matter how far their horizon is stretched.

Genuine multi-day-ahead warning needs a different kind of input: **solar-side precursor data** — specifically, coronal mass ejections (CMEs) detected in coronagraph imagery before they even leave the Sun. This feature adds that.

## What It Predicts (and What It Doesn't)

For the most relevant pending Earth-directed CME, the banner shows:

- **Probability** a storm (Dst ≤ −50 nT) follows this CME
- **Likely arrival time**, ± a stated margin of error
- **Estimated severity** (Dst, nT) *if* it hits

It does **not** claim precision it doesn't have. Read the [Evaluation](#evaluation) and [Known Limitations](#known-limitations) sections before trusting a specific number — this is a genuinely hard prediction problem, and the model's honest skill ceiling is modest.

## Data Sources

### Training: SOHO/LASCO CDAW Catalog

`https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/text_ver/univ_all.txt` — a single text file with every CME detected in LASCO coronagraph imagery since 1996 (~42,700 events as of mid-2026), manually reviewed by the CDAW team. This is the **definitive, high-quality** catalog and is what the model was trained on.

**It cannot be used live.** Its own header claims "last updated" dates that are current, but the actual event entries lag by **months** — the manual review process is slow. Checked directly: as of a request made in early July 2026, the newest event in the file was from **February 28, 2026**. Fine for training on history, useless for "is there a CME heading our way right now."

### Live: CACTus Real-Time Detector

`https://www.sidc.be/cactus/out/latestCMEs.html` — SIDC/Royal Observatory of Belgium's fully automated CME detection pipeline. No manual review, so it's fast: the latest entry when last checked was **~2.5 hours old**. This is what the live banner actually polls.

The tradeoff: CACTus measures different quantities than CDAW (median/min/max velocity instead of a linear + 2nd-order speed fit, no acceleration, a different halo-width convention). See [CACTus → CDAW Field Mapping](#cactus--cdaw-field-mapping-known-approximation).

### Why Not DONKI?

NASA's DONKI API (`api.nasa.gov/DONKI/CME`) would have been the best option — near-real-time *and* it includes source active-region location and WSA-ENLIL arrival-time simulations, which would likely have improved the probability/severity model meaningfully (see [Known Limitations](#known-limitations)). It was returning `503 Service Unavailable` throughout development (confirmed via two independent network paths, so it's a real outage on NASA's side, not a local issue). Worth retrying — see [Retraining](#retraining).

## Labeling Methodology

Historical Dst comes from the local OMNI2 archive (`data/omni2_all_years.dat.txt`, hourly resolution, 1963–present).

For each candidate CME, a "did a storm follow?" label was built by searching a **physics-based transit window**:

1. Estimate transit time kinematically: `hours ≈ 1 AU / linear_speed`.
2. Search a window centered on that estimate (±40%, floored at 12h, capped at 5 days) for the minimum Dst.
3. Label as a "hit" if that minimum is ≤ **−50 nT** (Moderate threshold), with the hit's time and Dst value recorded as the arrival-time and severity targets.

This is a known-noisy weak-labeling approach (multiple CMEs can cluster before one storm; not every storm has an associated catalog CME; a random Dst dip can coincidentally fall inside a CME's search window). Two design choices explicitly reduce that noise — see the history of iterations below, kept here because the *why* matters for anyone revisiting this:

| Iteration | Change | Effect |
|---|---|---|
| v0 | Flat 12–120h window for every CME, −30 nT threshold | 59.7% overall hit rate; narrow (non-Earth-directed) CMEs hit almost as often as halos (59.0% vs 70.0%) — mostly coincidence, not signal |
| v1 | Physics-based transit window (per-CME, speed-scaled) | Overall hit rate dropped to 31.8%; halo/narrow gap widened to 46.6% vs 30.6% — real signal, but still noisy |
| v2 (current) | **Restricted candidates to halo/partial-halo only** + **stricter −50 nT threshold** | 3,791 candidates (from 42,744), 22.7% hit rate; halo 28.0% vs partial-halo 20.8% vs narrow 13.2% (excluded, kept only as a sanity check) — clean monotonic gradient |

Narrow (non-halo) CMEs are excluded from training entirely — they're almost never Earth-directed, and including them was shown to add mostly coincidental "hits."

## Features

Built once per CME and passed to all three model heads:

| Feature | Source | Notes |
|---|---|---|
| `linear_speed`, `speed_initial`, `speed_final`, `speed_20r`, `accel` | Catalog kinematics | Core physical descriptors of the eruption |
| `width`, `mpa` | Catalog | Angular width, measurement position angle |
| `transit_estimate_h` | Derived | `1 AU / linear_speed`, in hours |
| `is_halo`, `is_partial_halo` | Catalog | Width-based flags |
| `precond_dst_mean`, `precond_dst_min`, `precond_kp_mean` | **OMNI2 Dst/Kp in the 48h before the CME** | Is the magnetosphere already disturbed? Turned out to be the single most important feature — see [Evaluation](#evaluation) |
| `cluster_count_72h`, `hours_since_prior_halo` | Catalog, self-referential | Multiple halo/partial-halo CMEs in quick succession ("CME cannibalism") is a known real driver of enhanced geoeffectiveness |
| `flare_flux`, `flare_data_available` | **GOES X-ray flares** — *optional* | Off by default (small severity-only gain, no probability-accuracy gain). See `docs/CME_XRAY_FLARE.md` for the full writeup — why it was tried, matching methodology, and three concrete reasons it only helped a little. |

## Model

`app.py` actually loads **one of two** saved model bundles, chosen by the "Include X-ray flare data" sidebar toggle:

- `data/cme_model.pkl` — base model (the features above, minus the X-ray row). Default.
- `data/cme_model_xray.pkl` — base model + `flare_flux`/`flare_data_available`. See `docs/CME_XRAY_FLARE.md`.

Both are three `scikit-learn` `GradientBoosting` models sharing the same feature set:

- **Classifier** — `GradientBoostingClassifier`, predicts P(storm). Hyperparameters chosen via `GridSearchCV` with `TimeSeriesSplit` (5 folds, no shuffling — every fold trains on the past and validates on a later slice, matching real deployment).
- **Arrival regressor** — `GradientBoostingRegressor`, predicts hours from CME to storm minimum. Trained only on rows where a storm actually occurred.
- **Severity regressor** — `GradientBoostingRegressor`, predicts the storm's minimum Dst. Also trained only on hits.

Train/test split is **chronological**, not random (train ≤ 2023-05-17, test after) — solar activity is autocorrelated across the 11-year solar cycle, so a random split would leak nearby-in-time events between train and test and overstate accuracy.

## Evaluation

Measured on the chronological holdout (756 test events, 2023-05 to 2026-02):

| Metric | Value | Reference point |
|---|---|---|
| Classifier AUC | 0.609 | 0.5 = random, 1.0 = perfect |
| Brier score | 0.180 | 0.189 = naive "always predict the base rate" |
| Precision / recall @ 0.5 threshold | 65% / 11% | 25% test-set base rate |
| Precision / recall @ 0.3 threshold | 37% / 26% | |
| Arrival time MAE | 13.3h | 17.2h = naive `1AU/speed` estimate alone |
| Severity MAE | 42.0 nT | 45.0 nT = naive "always predict the mean" |

**Reading this honestly:** the model has real, non-trivial skill — it clearly beats naive baselines on every metric — but AUC ~0.61 and 11–26% recall mean it is **not** a reliable per-event predictor. When it flags something at high confidence (≥0.5), it's right about two-thirds of the time, but it misses most actual storms (low recall) rather than over-alarming. Preconditioning (`precond_dst_min`) is the single largest driver of the classifier's decisions (37% of total feature importance) — more important than any kinematic property of the CME itself.

This ceiling is expected: LASCO/CACTus coronagraph imagery cannot see a CME's **internal magnetic field orientation** (Bz), which is the dominant physical driver of geoeffectiveness. That information genuinely doesn't exist in this data — no amount of feature engineering or tuning on this feature set will fix it. Closing that gap needs either DONKI's source-region/ENLIL data or an in-situ L1 measurement (at which point you're back to the existing 1h/3h/6h nowcast, not a multi-day forecast).

## CACTus → CDAW Field Mapping (Known Approximation)

`parse_cactus_catalog()` in `app.py` translates CACTus's live fields into the CDAW-shaped feature vector the model was trained on:

| Model feature | CACTus source | Justification |
|---|---|---|
| `linear_speed` | `v` (median velocity) | Closest available single-speed summary |
| `speed_initial` | `minv` | Brackets the velocity range, same role as CDAW's early-fit speed |
| `speed_final` | `maxv` | Brackets the velocity range, same role as CDAW's late-fit speed |
| `speed_20r` | `v` | CACTus doesn't extrapolate to a fixed height; median is the best available stand-in |
| `accel` | `(maxv − minv) / dt0` | Rough proxy — velocity spread over the liftoff duration, not a true kinematic fit |
| `width`, `mpa` | `da`, `pa` directly | Same physical quantities, compatible conventions |
| `is_halo` | `da ≥ 270` | CACTus's own "IV" halo tier |
| `is_partial_halo` | `90 ≤ da < 270` | CACTus's own "II"/"III" tiers |

This is a **documented approximation, not a validated equivalence** — CACTus and CDAW are different detection algorithms with known systematic differences in measured speed/width. Predictions made on live CACTus data should be read as coarser than the offline-evaluated numbers above (the banner UI says this explicitly). Retraining directly on CACTus historical data would remove this gap entirely — see [Retraining](#retraining).

## How It's Wired Into the App

Everything lives in `app.py`, integrated into the **existing** Storm Alert Banner (not a separate banner):

1. `fetch_cme_catalog()` — pulls & parses CACTus's latest-CMEs page (`st.cache_data`, 30 min TTL).
2. `fetch_cme_precond_data()` — 7-day Dst + 3-hourly Kp (`st.cache_data`, 30 min TTL), used only for the preconditioning features above — independent of the live dashboard's own 48h display window, since a candidate CME can be up to 5 days old and its preconditioning window looks 48h further back than that.
3. `load_cme_model()` — loads `data/cme_model.pkl` (`st.cache_resource`).
4. `compute_cme_outlook(now_ts, use_xray)` — finds all halo/partial-halo CMEs from the last `CME_CANDIDATE_DAYS` (5) days, builds their feature vectors (fetching live GOES flare data too when `use_xray=True` — see `docs/CME_XRAY_FLARE.md`), runs all three model heads, discards any whose predicted arrival window (`arrival_time + arrival_mae_h`) has already passed, and returns the single **highest-probability** remaining candidate (or `None`).
5. The result renders as a `🛰️ CME outlook:` line inside both banner states (alert and "Quiet Conditions"), wrapped in a `try/except` so a failure here (e.g. CACTus or NOAA being down) never breaks the rest of the dashboard.

## Known Limitations

- **CACTus field-mapping approximation** — see above. Not retrained on CACTus data yet.
- **AUC ceiling ~0.61** — no magnetic-orientation data available from either source used.
- **DONKI unavailable** — would likely help (source location, ENLIL simulation) but was down (503) throughout development.
- **Low recall (11–26%)** — the banner will under-alarm more often than over-alarm at any reasonable confidence threshold. It is a useful "elevated attention" signal, not a complete warning system — a quiet banner does not guarantee a quiet magnetosphere.
- **Small positive class** — only 862 "hit" events in the whole 1996–2026 training set; the severity/arrival regressors in particular are trained on a few hundred examples.
- **GOES X-ray flare association tried, small gain** — see `docs/CME_XRAY_FLARE.md`. Off by default; severity-only improvement, no probability-accuracy gain, for concrete measured reasons (not just "didn't help").

## Retraining

To improve this model later:

1. **Retry DONKI** (`api.nasa.gov/DONKI/CME`) — if it's back up, pulling source active-region longitude and linked ENLIL arrival analyses is the most promising single improvement, since it's the closest available proxy for what LASCO/CACTus can't see. This would likely help more than the X-ray flare feature did, since it's a closer (if still imperfect) proxy for magnetic orientation.
2. **Retrain directly on CACTus historical data** once their archive endpoint (`sidc.be/cactus/catalog/LASCO/2_5_0/cme_lz.txt`) is fixed on their end — it was serving a stale 2015-cutoff fallback as of this writing ("we are experiencing a problem with the server"). This would remove the CACTus→CDAW approximation entirely by making training and serving use the same measurement source.
3. The training pipeline (labeling, feature engineering, `GridSearchCV` + `TimeSeriesSplit`) is reusable as-is — only the raw catalog source needs swapping. `cme_model.ipynb` already trains and saves two model variants side-by-side (Sections 12-13); the same pattern extends to a third if DONKI data gets added.
