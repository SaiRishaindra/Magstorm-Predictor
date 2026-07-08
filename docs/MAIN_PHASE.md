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
                        MODEL FIRES HERE     predicts   RECOVERY MODEL FIRES HERE
                        (fresh crossing      depth +    (once peak is observed)
                         into storm)         timing     predicts time back to quiet
```

- **Model A/B** (`app.py`): short-term Dst nowcast/forecast from live solar wind (+1h to +24h).
- **CME model** (`cme_model.ipynb`): multi-day-ahead — "a CME is coming in a few days."
- **This model**: fires at the **start of the main phase** (Dst freshly crosses into storm) — "a storm just began;
  here's how deep it's headed and when it'll bottom out."
- **Recovery-phase model** (`data/recovery_model.pkl`, trained in `main_phase.ipynb` Section 12): fires once the
  peak is *observed* (not predicted) — "the storm has peaked; here's when it'll return to quiet." See
  [Recovery-Phase Model](#recovery-phase-model) below.

## What It Predicts

For the most recent detected storm onset, the banner shows:

- **Severity group** — three groups: {G1,G2} minor/moderate, {G3} strong, {G4,G5} severe/extreme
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

19 features (13 original onset-time features + 6 added after an ablation study — see below):

| Group | Features | Notes |
|---|---|---|
| Onset depth/rate | `onset_dst`, `onset_drop_rate` | How deep Dst already is at onset, and how steeply it's plunging (nT/h, negative = steeper) — the strongest onset signals |
| Shock kinematics | `onset_pressure_jump`, `onset_speed`, `onset_bz`, `onset_by`, `onset_density`, `onset_bt` | `onset_bt` (total field magnitude) added — see below |
| Activity at onset | `onset_ae` (substorm/auroral), `onset_kp` | |
| Solar-cycle phase | `onset_f107` (10.7 cm solar flux) | Top severity-classifier feature — the "check other data" effort paid off here |
| Coupling | `onset_newell` | Newell coupling function — `v^(4/3) · Bt^(2/3) · sin^(8/3)(clock_angle/2)`, a validated geoeffectiveness proxy |
| Preconditioning | `precond_dst_mean`, `precond_dst_min`, `precond_kp_mean`, `precond_ae_max` (48 h before onset) | `precond_ae_max` added — see below |
| Post-onset persistence | `fh_mean_ey`, `fh_integrated_ey`, `fh_min_bz` (1h–4h after onset) | Whether southward driving *continues* just after onset, not just its value at the instant of onset — see below |

### Feature ablation (added 6 features on top of the original 13)

A broader candidate list (~20 features across onset IMF components, shock jumps, coupling functions,
post-onset trend, extended preconditioning, and ionospheric TEC) was tested empirically via chronological
train/test ablation, not chosen by theory alone. Full candidate list and results are preserved in the project
history; summary:

- **Kept** (measured real, consistent importance): `onset_bt`, `onset_newell`, `precond_ae_max`, `fh_mean_ey`,
  `fh_integrated_ey`, `fh_min_bz` — the post-onset Bz-persistence trio (`fh_*`, a 1–3h window starting 1h after
  onset) turned out to be the single strongest addition, which makes physical sense: whether southward driving
  *continues* just after onset is a better predictor than its instantaneous value at the onset hour.
- **Dropped — near-zero measured importance**: `onset_clock_angle`, `precond_dst_std`, `fh_southward_duration`,
  `onset_epsilon`, `fh_mean_bz`, `fh_integrated_bz`, `precond_kp_max`, `precond_ae_mean`, `onset_speed_jump`,
  `onset_density_jump`, `onset_al`, `onset_au`.
- **Dropped — poor data availability**: `onset_temperature` (29.7% NaN in OMNI2), `onset_pc` (21.9% NaN),
  `onset_al`/`onset_au` (11% NaN) — including these in the ablation shrank usable training events by ~19% for
  no measured benefit.
- **Rejected a tempting-looking longer post-onset window**: testing 6h/12h/24h post-onset windows (instead of
  3h) showed intensity MAE improving monotonically with window length while duration MAE stayed flat/noisy —
  the tell that this was **data leakage**, not signal. A storm's own minimum is often reached within 24h of
  onset, so a 24h "post-onset" feature window can extend past the minimum itself, partly predicting the outcome
  from data measured after it happened. The 3h window is the largest window confirmed leak-free.
- TEC (ionospheric data) was **not** retested — see [below](#the-tec-investigation-and-why-it-was-dropped),
  already shown not to move intensity/duration MAE.

## Model Architecture

Two-stage stratified, 7 sub-models total (all `scikit-learn` `GradientBoosting`):

1. **Stage 1 — severity classifier**: 3-way multiclass, predicts `minor_moderate` ({G1,G2}, Dst > −100 nT),
   `strong` ({G3}, −200 < Dst ≤ −100 nT), or `severe_extreme` ({G4,G5}, Dst ≤ −200 nT). Originally a binary
   {G1,G2} vs {G3,G4,G5} split; G3 was split out from the extreme tail into its own group since it's far more
   common than G4/G5 (278 vs 53 events) and NOAA's own G-scale treats them as distinct severities. Tuned via
   `GridSearchCV` + `TimeSeriesSplit` (5 folds, no shuffling), scored on one-vs-rest macro AUC.
2. **Stage 2 — per-group regressors**: three specialist pairs (intensity + duration), one per severity group. At
   inference, each event is routed to a pair by the Stage-1 *prediction* (not the true group), because severity
   isn't known yet — this is *predict-then-route*, unlike the app's Stratified Ensemble which routes on
   already-observed current Dst.

Train/test split is **chronological** (80/20 by time), not random — solar activity is autocorrelated across the
~11-year cycle, so a random split would leak nearby events and overstate accuracy.

**Group sizes** (train / test): `minor_moderate` 2033 / 521, `strong` 145 / 25, `severe_extreme` 27 / 6 — the
severe_extreme regressor pair is trained and evaluated on a small sample, so its individual numbers are less
statistically solid than the other two groups (same caveat the 2-group model already had for its {G3,G4,G5}
tail, just now isolated to the smaller of the two tail groups instead of spread across both).

## Evaluation

Chronological holdout (552 test events, 2016-08 to 2026-05). 95% CIs are bootstrapped (1,000 resamples of the
test set) — see `main_phase.ipynb` Section 11:

| Metric | Original (13 feat, buggy duration label) | Current (19 feat, fixed duration label) | 95% CI |
|---|---|---|---|
| Severity classifier AUC (one-vs-rest macro, 3 groups) | 0.823 (binary) | **0.938** | [0.895, 0.977] |
| Severity classifier accuracy | 91.9% (binary) | **95.5%** | [93.8%, 97.1%] |
| Intensity MAE | 17.3 nT (naive: 27.7 nT) | **10.4 nT** | [8.8, 12.0] nT |
| Duration MAE | 26.9 h (naive: 30.1 h) | **5.1 h** | [4.7, 5.5] h |

**Read the CIs before trusting small deltas.** A change that moves intensity MAE from 10.4 to 10.3 nT (for
example) is well inside this ±1.6 nT band and should not be treated as a real improvement — this is exactly
what happened when several alternative model families were benchmarked (see
[Model Architecture](#model-architecture) ablation note): all of them landed inside this same noise band.

### Per-group breakdown — the blended average hides the real picture

The single "10.4 nT" headline number is dominated by the 521 `minor_moderate` test events (out of 552) and
badly understates error on the storms that actually matter operationally:

| Group | Test n | Intensity MAE | Duration MAE |
|---|---|---|---|
| `minor_moderate` (G1/G2) | 521 | **7.1 nT** | 5.1 h |
| `strong` (G3) | 25 | **52.9 nT** | 5.8 h |
| `severe_extreme` (G4/G5) | 6 | **121.5 nT** | 6.2 h |

On the rarest, most severe storms — the ones a user most needs an accurate warning for — the model is off by
50–120 nT on average, not ~10 nT. This is expected given the tiny sample sizes (25 and 6 test events
respectively) rather than a modeling failure per se, but it means **the headline metric should not be quoted
alone** when describing this model's real-world reliability. Any future work on the severe tail (more historical
G4/G5 events, a different model for that group specifically) should be judged against these per-group numbers,
not the blended one.

Much sharper than the CME model (AUC 0.61) — expected, since this scores an *already-happening* storm rather than
forecasting a remote future event.

### The duration-label bug (found investigating why duration MAE ~27h looked wrong)

The original duration figure — 27h MAE — looked suspicious against a **true median main-phase duration of only
~12h** (the labeling searched forward from onset up to a flat 120h/5-day cap for the Dst minimum). Checked
directly: **91.3% of events with a labeled duration > 48h** (92.9% of events sitting near the 120h cap) had a
**separate, later onset occur before the labeled minimum was reached** — meaning the duration/intensity label
for those events was picking up a different, unrelated storm's dip, not a continuation of the original main
phase. This produced a heavily right-skewed, partly-garbage duration target (mean 31h vs median 12h, 9.9% of
events piled up at the 120h cap) that no feature set could have realistically predicted well.

**Fix:** truncate the forward search for the main-phase minimum at the *next detected onset*, if one occurs
before the 120h cap, instead of always searching the full 120h. This alone — before any of the new features
above — took duration MAE from ~27h to ~5.2h and meaningfully improved the classifier and intensity regressor
too (they'd been training/testing on the same contaminated events). The true post-fix duration distribution is
much tighter: median 3h, p90 17h, only 0.4% of events beyond 72h — a realistic single-storm main-phase duration
distribution, not an artifact of the label's search window.

This is the same class of bug as the [onset-detection v1→v2 fix](#onset-detection) — a search/detection window
running past the event boundary it should have stopped at — just found on the labeling side this time, via
digging into why duration wasn't improving with new features rather than assuming it was a hard prediction
ceiling.

Feature importance (current model) is led by `fh_mean_ey`, `fh_min_bz`, and `fh_integrated_ey` — the post-onset
persistence trio — followed by `onset_dst`, `onset_drop_rate`, `onset_speed`, and `onset_bt`.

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

### Follow-up: Regional TEC (the approach flagged above as "not pursued")

Revisited later with genuinely better data: NASA SPDF's `tec15min_igs` archive (`data/download_tec.ps1`,
`data/tec_cache/`) — a **15-minute, full 71×73 lat/lon grid** (1995, then 1998–2026 continuously), a real
upgrade over the earlier 2-hour global-mean CODE IONEX attempt in both time resolution and — critically — actual
spatial resolution, which is what the original attempt's failure was attributed to.

**Coverage:** downloaded per onset-event date only (not a full backfill) — 1,148 of 1,650 needed dates
successfully fetched (the rest are genuine archive gaps, concentrated in 1998, the archive's earliest sparse
year). This gives **1,191 of 4,278 onset events (28%) a matched TEC value** — better than the original
investigation's 12.3%, but still a minority of the full dataset.

**Three variants tried, all measured, none conclusively confirmed:**

| Variant | Feature(s) | Same-subset baseline MAE | With TEC | Bootstrap 95% CI on delta |
|---|---|---|---|---|
| Concurrent (at onset), all-longitude equatorial band | `equatorial_tec`, `tec_spatial_anomaly` (mean TEC in ±20° lat, spatial anomaly vs global mean, at the onset timestamp) | 15.54 nT (n=233 test) | 14.58 nT | **[-2.86, +0.10]** — crosses zero |
| Concurrent, dusk-sector-narrowed | Same, but restricted to the 12:00–18:00 local-time sector (where prompt-penetration effects are strongest per the literature) | 15.54 nT | 14.69 nT (**worse** than all-longitude) | [-2.61, +0.40] — crosses zero |
| Precursor (pre-onset window) | `precond_tec_mean/min/anomaly` over the 24h before onset — analogous to the existing `precond_dst_mean` pattern | 11.08 nT (n=44 test) | 11.44 nT | [-1.77, +2.11] — crosses zero, but n too small to mean much |

**Why dusk-sector-narrowing made things worse, not better:** restricting to a local-time band means averaging
far fewer grid cells at any moment, so the noise increase apparently outweighed the gain from better physical
targeting. The all-longitude average, despite being less precisely targeted, benefits from more spatial
smoothing.

**Why the precursor variant collapsed:** it needs the onset date *and* the day before, but the bulk download
only fetched exact onset dates — so precursor coverage fell to 225 events (44 in test), an order of magnitude
too small to say anything. This is a data-coverage gap, not a finding about the hypothesis itself; it remains
genuinely untested.

**A real trained artifact was built anyway** — `data/main_phase_tec_model.pkl`, same 3-way-classifier +
per-group-regressor architecture as production, trained on the 1,191-event TEC-covered subset (all-longitude
variant). Classifier AUC 0.821, accuracy 91.0%, intensity MAE 14.45 nT, duration MAE 5.49 h (both beat naive).
`tec_spatial_anomaly` and `equatorial_tec` rank #11 and #13 of 21 features by importance — real and nonzero
(unlike the original global-mean `tec_anomaly`'s exact zero), but modest, well behind `fh_min_bz`. This model's
absolute numbers trail full production (14.45 vs 10.4 nT) primarily because of the smaller/more-restricted
training set (928 vs 2,205 events), not because TEC hurts.

**Conclusion — not adopted into production.** Every variant leans toward a small positive effect, none clears
statistical significance at the sample sizes available, and even a best-case effect size would be modest (TEC
never ranks above 11th of 21 features in any variant). The cost of fully resolving the ambiguity (multi-day
precursor downloads at ~3.6GB, or waiting years for more storms to accumulate TEC coverage) isn't justified by
the expected payoff. Documented here as **tested and inconclusive** — a real, nonzero signal exists, but not one
worth the ongoing data-engineering cost right now. Revisit if TEC coverage naturally grows (e.g. if the live
GloTEC feed is later used to build coverage forward from today) or if a future storm cycle produces enough new
covered events to meaningfully shrink the confidence intervals above.

## Conformal Prediction Intervals

Added as Tier 1.1 — a point estimate plus one global MAE hides that error scale varies enormously by severity
group (see [Per-group breakdown](#per-group-breakdown--the-blended-average-hides-the-real-picture): 7.1 nT for
`minor_moderate` vs 121.5 nT for `severe_extreme`). Instead of a flat ± band, each group gets its own 80%
prediction interval built from CV-conformal residuals (5-fold out-of-fold predictions on train, pooled to the
80th-percentile absolute residual).

**Verified, not assumed:** empirical coverage was checked on the held-out test set rather than trusting the
theory blindly. `minor_moderate` genuinely lands close to the 80% target (77.4% intensity, 84.8% duration) and
is marked `reliable: True`. `strong` and `severe_extreme` measure only 33–38% coverage despite the same
procedure — with just 145 and 27 training events respectively, the CV residual quantile itself is too noisy for
the conformal guarantee to hold in practice. Both are marked `reliable: False` rather than silently shown as if
they were statistically valid.

**Wired into the app:** `compute_main_phase_outlook()` reads `conformal_intervals` from the saved model and uses
it in place of the flat global MAE whenever available; unreliable-group intervals are shown but explicitly
labeled "low-confidence" in the banner. Saved as a `conformal_intervals` key inside `data/main_phase_model.pkl`
(built in `main_phase.ipynb` Section 13) rather than a separate file.

## Recovery-Phase Model

Added as Tier 1.5 of the improvement roadmap — the missing third leg of the storm lifecycle (onset → peak was
already covered; peak → quiet was not). Fires once a storm's peak is **observed** in the live data (i.e. once
the main-phase model's own `resolved_from_data` guardrail has triggered — see
[What It Predicts](#what-it-predicts)), and predicts how many more hours until Dst climbs back to quiet
(≥ −20 nT, the same threshold used to define a "quiet" period before onset).

**Labels:** for every historical onset's peak, search forward for the first hour Dst ≥ −20 nT, truncated at the
*next* detected onset if one occurs first — same anti-contamination fix used for the main-phase duration label
(see [The duration-label bug](#the-duration-label-bug-found-investigating-why-duration-mae-27h-looked-wrong)).
Events that don't recover within a 240h (10-day) cap or before the next onset are dropped as censored rather
than mislabeled.

**Features (8):** `peak_dst` (how deep it got), `duration_to_peak_h`, `onset_kp`, `onset_f107`, `onset_ae`,
`severity_code`, and a 1–4h post-*peak* Bz/speed window (`post_peak_bz_mean`, `post_peak_speed_mean`) — mirrors
the main-phase model's `fh_*` post-onset features, but centered on the peak instead of the onset: sustained
southward Bz or high solar wind speed *after* the peak prolongs recovery.

**Model:** single `GradientBoostingRegressor`. **Artifact:** `data/recovery_model.pkl`. **Notebook:**
`main_phase.ipynb` Section 12.

**Evaluation** (chronological holdout, 534 test events): recovery-duration MAE **8.5h** vs naive mean-prediction
**16.3h** — a genuine, non-trivial improvement (~48% better than naive), not just noise. Feature importance is
dominated by `peak_dst` (0.76) and `post_peak_speed_mean` (0.09) — both physically sensible: deeper storms and
sustained high-speed solar wind after the peak both prolong the return to quiet.

**Wired into the app:** `compute_main_phase_outlook()` computes a recovery estimate whenever `resolved_from_data`
is true, shown in the Storm Alert Banner as "est. recovery to quiet <time> (±Nh)" alongside the observed-peak
line, and persisted into `data/archive.json` when the storm is archived (`recovery_time` field). Best-effort —
wrapped in its own try/except so a failure here never breaks the rest of the banner.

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
- **Duration prediction now uses a 1–3h post-onset window** (`fh_*` features) — a small trade of lead time for
  a much stronger signal (see the [duration-label bug fix](#the-duration-label-bug-found-investigating-why-duration-mae-27h-looked-wrong)
  above). Longer windows (6h+) were tested and rejected — they leak information about the storm's own outcome.
- **AE imputed live** — no real-time AE feed for `onset_ae` or the newer `precond_ae_max`; low-importance, so
  minor impact, but the live prediction is very slightly less informed than the offline-validated numbers.
- **Hourly-resolution onset detection** — a Dst downward crossing at hourly cadence is coarser than a true
  minute-cadence catalog; for the fastest storms (Dst plunging tens of nT/h), the onset hour may already be well
  into the main phase, limiting lead time. The observed-Dst override ensures the *displayed* peak is still correct
  even when the one-shot prediction can't be.
- **G4/G5 are rare** — now split into their own `severe_extreme` group (27 train / 6 test events) rather than
  folded into a combined {G3,G4,G5} group. This gives G3 its own dedicated regressor pair (145 train events,
  much more solid), but the severe_extreme pair itself is still trained/evaluated on a small sample — treat its
  individual intensity/duration numbers as the least statistically solid of the three groups. **Measured
  impact:** intensity MAE is 7.1 nT on `minor_moderate` events vs 52.9 nT on `strong` and 121.5 nT on
  `severe_extreme` — see [Per-group breakdown](#per-group-breakdown--the-blended-average-hides-the-real-picture).
- **Model family is not the bottleneck** — GradientBoosting, XGBoost, LightGBM, RandomForest, HistGB, and
  soft-vote ensembles of all of them were benchmarked head-to-head on the identical chronological split. All
  landed within the bootstrap noise band (±1.6 nT intensity, ±0.4h duration — see
  [Evaluation](#evaluation)). Further improvement needs new data (sub-hourly OMNI, more severe-storm history,
  CME linkage) or better features, not a different tabular model family.
