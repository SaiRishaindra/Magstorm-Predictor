# Main-Phase Intensity & Duration Model — Design Notes 🌩️

How the "🌩️ Main-phase outlook" line in the Storm Alert Banner works: what it predicts, when it fires, how it was
trained, and its honest limits. Companion to `main_phase.ipynb` (the training pipeline).

---

## Table of Contents

- [Why This Exists](#why-this-exists)
- [Where It Sits in the Storm Timeline](#where-it-sits-in-the-storm-timeline)
- [What It Predicts](#what-it-predicts)
- [Data & the OMNI2 Column Fix](#data--the-omni2-column-fix)
- [Onset Detection](#onset-detection)
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Evaluation](#evaluation)
- [The TEC Investigation (and why it was dropped)](#the-tec-investigation-and-why-it-was-dropped)
- [How It's Wired Into the App](#how-its-wired-into-the-app)
- [Known Limitations](#known-limitations)

---

## Why This Exists

The initial phase of a geomagnetic storm — the sudden magnetospheric compression when a solar-wind shock hits — is
itself nearly impossible to predict more than the ~15–60 min of L1 travel time ahead (same limit as Model A/B). But
once it *has* hit, there's a genuinely useful question the moment-of-impact data can answer: **how bad is the main
phase going to get, and how long until it bottoms out?** That's the window to actually do something before the storm
peaks — and it's what this model provides.

## Where It Sits in the Storm Timeline

```
   initial phase        main phase                     recovery phase
   (brief compression)  (Dst drops into storm -> min)  (Dst climbs back)
                        ^                    ^          ^
                        MODEL FIRES HERE     predicts   (not modelled -- see note below)
                        (fresh crossing      depth +
                         into storm)         timing
```

- **Model A/B** (`app.py`): short-term Dst nowcast/forecast from live solar wind (+1h to +24h).
- **CME model** (`cme_model.ipynb`): multi-day-ahead — "a CME is coming in a few days."
- **This model**: fires at the **start of the main phase** (Dst freshly crosses into storm) — "a storm just began;
  here's how deep it's headed and when it'll bottom out."
- **Recovery phase**: explicitly out of scope for now (a future model could predict recovery duration from storm
  depth + ongoing IMF driving, using only data already on hand — no new source needed).

## What It Predicts

For the most recent detected storm onset, the banner shows:

- **Severity group** — {G1,G2} minor/moderate vs {G3,G4,G5} strong/severe/extreme
- **Intensity** — the Dst minimum the main phase will reach (± MAE)
- **Duration / peak timing** — hours from onset to that minimum, surfaced as "peak in ~Nh"

**Reality overrides the forecast once the storm resolves.** The prediction is a one-shot estimate made at onset. As
the storm plays out, the live app compares it against the *actual* observed Dst path since onset:
- The **live displayed** intensity ("expected peak") is never allowed to be shallower than the deepest Dst already
  observed (a guardrail — you can't peak shallower than where you already are).
- Once Dst has clearly bottomed out and started recovering, the banner switches to showing the **observed** minimum
  and time ("peaked −170 nT (observed), now recovering") rather than continuing to assert a forecast the data has
  already settled — and alongside it shows the model's **raw onset-time prediction** ("model had predicted −48 nT
  by …") so you can see what was calculable *before the main phase* versus what actually happened.

The guardrail clamp applies **only** to the live "expected peak" figure. The raw model prediction is retained
unmodified (in `predicted_intensity_dst`) precisely so the after-the-fact comparison is honest — otherwise the clamp
would drag the "prediction" down onto the observed value and the two would always look identical.

## Data & the OMNI2 Column Fix

Trained entirely on the **NASA OMNI2 hourly archive** (`data/omni2_all_years.dat.txt`, 1963–present) already on
disk. No external fetch for training.

**A bug was found and corrected here.** `app.py`'s historical OMNI2 parser (used by the Storm Replay tab) has
several column indices wrong — verified word-by-word against NASA's format doc
(https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text):

| `app.py` `OMNI_COLS` | actually reads | correct index |
|---|---|---|
| `By: 12` | Bx GSE/GSM | By GSM = 15 |
| `Bz: 13` | By GSE | Bz GSM = 16 |
| `Kp: 41` | AE-index | Kp = 38 |
| `density: 26` | flow latitude angle | density = 23 |

`main_phase.ipynb` uses the **corrected** indices (with a parsed-range sanity check). **Fixing `app.py`'s Storm
Replay parser is a separate, still-open task** — flagged here so the discrepancy is documented.

## Onset Detection

An onset is a **fresh downward crossing into storm**: the first hour where Dst drops to **≤ −30 nT** having been
**quiet (peaked ≥ −20 nT) in the preceding 6 hours** — a genuine transition from quiet into storm. Onsets within a
12-hour window are de-duplicated (keeping the first crossing).

**This replaced a broken v1 definition** (see the writeup below), which used "a sharp positive Dst jump ≥ 15 nT/h"
as the trigger. That was wrong two ways: (1) at hourly resolution the classic sudden-commencement positive spike is
often invisible — the real onset shows up as a *plunge*, not a jump; and (2) recovery-phase bounces (Dst climbing
back up mid-storm) produce large positive jumps that got mistaken for fresh onsets. The v1 model detected the wrong
moment on real storms and reported a shallow recovery value as the "peak."

> ### The v1 → v2 fix (worked example)
> On the **4 July 2026** storm, the real onset was a plunge at 02:00 UTC (Dst +11 → −80), bottoming at **−170 nT at
> 05:00**. v1's +jump detector saw no jump there, and instead fired on the 13:00 *recovery* bounce (−95 → −70,
> +25 nT/h) — anchoring everything on the wrong moment and displaying the shallow −75 nT tail as the peak. v2's
> fresh-downward-crossing detector correctly catches 02:00, from which the true −170 minimum is visible.

Detected ~4,278 onsets across 1963–2026 with the v2 definition — real storm-starts, not recovery-bounce noise.

## Features

13 onset-time features — everything measurable as the storm begins, plus the pre-storm state:

| Group | Features | Notes |
|---|---|---|
| Onset depth/rate | `onset_dst`, `onset_drop_rate` | How deep Dst already is at onset, and how steeply it's plunging (nT/h, negative = steeper) — the strongest onset signals |
| Shock kinematics | `onset_pressure_jump`, `onset_speed`, `onset_bz`, `onset_by`, `onset_density` | |
| Activity at onset | `onset_ae` (substorm/auroral), `onset_kp` | |
| Solar-cycle phase | `onset_f107` (10.7 cm solar flux) | Top severity-classifier feature — the "check other data" effort paid off here |
| Preconditioning | `precond_dst_mean`, `precond_dst_min`, `precond_kp_mean` (48 h before onset) | |

## Model Architecture

Two-stage stratified, 5 sub-models total (all `scikit-learn` `GradientBoosting`):

1. **Stage 1 — severity classifier**: predicts {G1,G2} vs {G3,G4,G5}. Tuned via `GridSearchCV` + `TimeSeriesSplit`
   (5 folds, no shuffling).
2. **Stage 2 — per-group regressors**: two specialist pairs (intensity + duration), one per severity group. At
   inference, each event is routed to a pair by the Stage-1 *prediction* (not the true group), because severity
   isn't known yet — this is *predict-then-route*, unlike the app's Stratified Ensemble which routes on
   already-observed current Dst.

Train/test split is **chronological** (80/20 by time), not random — solar activity is autocorrelated across the
~11-year cycle, so a random split would leak nearby events and overstate accuracy.

## Evaluation

Chronological holdout (559 test events, 2016-05 to 2026-05):

| Metric | Value | Naive baseline |
|---|---|---|
| Severity classifier AUC | **0.823** | 0.5 |
| Severity classifier accuracy | **91.9%** | — |
| Intensity MAE | **17.3 nT** | 27.7 nT (always predict the mean) |
| Duration MAE | **26.9 h** | 30.1 h (always predict the mean) |

Much sharper than the CME model (AUC 0.61) — expected, since this scores an *already-happening* storm rather than
forecasting a remote future event. Intensity prediction beats naive substantially (aided by `onset_dst` — the storm
is already at a known depth when detected). Duration is the weaker prediction, because how long the main phase lasts
depends heavily on how long IMF Bz stays southward *after* the onset — information the onset moment doesn't fully
contain.

Feature importance is led by `onset_f107`, `onset_kp`, and `onset_drop_rate` (the steeper the initial plunge, the
deeper the storm).

## The TEC Investigation (and why it was dropped)

Full reproducible pipeline (fetch → parse → merge → train → evaluate, with real predicted-vs-observed examples) is
in **`tec_investigation.ipynb`**. Summary:

Ionospheric Total Electron Content was investigated as an extra feature — physically, the initial-phase TEC response
(prompt penetration) reflects shock strength, so it *should* help intensity. Real historical TEC was fetched from
CODE's IONEX global maps (1999+; 344 of 2,793 v2 onset events have cached coverage — 12.3%, since the local cache
holds a sample of the 1999+ era rather than a full backfill).

**It didn't help where it counts.** Trained head-to-head on the identical event subset:

| Metric | Baseline | With TEC |
|---|---|---|
| Classifier AUC | 0.823 | 0.862 |
| Classifier accuracy | 91.9% | 92.3% |
| Intensity MAE | 17.3 nT | 17.2 nT (no real change) |
| Duration MAE | 26.9 h | 26.9 h (no change) |

`tec_global_mean` does rank 4th in classifier feature importance (13.0%) — it's not ignored — but `tec_anomaly` (the
feature actually designed to isolate a storm-driven ionospheric response from the ordinary diurnal cycle) gets
**zero** importance in every model. The classifier AUC bump is consistent with `tec_global_mean` mostly restating
solar-cycle phase the model already has via `onset_f107`, not adding an independent signal — and the two numbers
that actually reach the user (intensity, duration) don't move at all. A **region-specific** TEC feature (a specific
latitude/local-time sector rather than a global mean) might carry real signal, since prompt penetration is a
localized effect that a global average would wash out — but that's a materially larger lift (needs the full lat/lon
IONEX grid, not just the cached global-mean scalar) and wasn't pursued here.

TEC was dropped from the final model. The cached data remains in `data/ionex_cache/` for anyone who wants to revisit
with a regional approach.

## How It's Wired Into the App

In `app.py`:

- `load_main_phase_model()` — loads `data/main_phase_model.pkl` (`st.cache_resource`).
- `fetch_f107_now()` — latest 10.7 cm flux from NOAA (`st.cache_data`, 1 h TTL; slow-changing).
- `compute_main_phase_outlook(df)` — scans the last `MP_ONSET_LOOKBACK_H` (72 h) of the live engineered frame for a
  fresh downward crossing into storm (Dst ≤ −30 nT from a quiet prior 6 h); if found, builds the feature vector at
  that onset (preconditioning from the live window), runs the classifier + routed regressors, then applies the
  observed-Dst guardrail and recovery override described in [What It Predicts](#what-it-predicts). **AE-index has no
  clean live JSON feed, so it's imputed with the model's stored training median** — only ~2% importance, so this
  degrades gracefully rather than breaking inference.
- Renders as a `🌩️ Main-phase outlook:` line inside the existing Storm Alert Banner (both states), wrapped in
  `try/except` so any failure never breaks the dashboard. The line only appears when an onset is actually detected —
  during quiet conditions it's silent.

## Known Limitations

- **Only fires after a storm starts** — by design. It is not an early-warning system; it's a "now that it's
  starting, here's how bad it gets" system.
- **Duration is the weaker prediction** — main-phase length depends on post-onset IMF Bz persistence, which the
  onset moment can't fully see.
- **AE imputed live** — no real-time AE feed; low-importance, so minor impact, but the live prediction is very
  slightly less informed than the offline-validated numbers.
- **Hourly-resolution onset detection** — a Dst downward crossing at hourly cadence is coarser than a true
  minute-cadence catalog; for the fastest storms (Dst plunging tens of nT/h), the onset hour may already be well
  into the main phase, limiting lead time. The observed-Dst override ensures the *displayed* peak is still correct
  even when the one-shot prediction can't be.
- **G4/G5 are rare** — folded into the "strong_plus" group rather than modelled individually, because there are too
  few extreme events to support a dedicated split. So intensity for the most extreme storms rests on relatively few
  examples.
