# Improvement Roadmap — Every Lever Worth Pulling

A ranked, execution-ready plan for improving all four models (Model B, Model A, CME Outlook, Main-Phase).
Organized so you can work top-to-bottom. Each item states what to do, how, the expected payoff, and how to
verify it worked. Includes proven fixes as well as speculative-but-physically-motivated ideas (marked 🧪 —
"try and measure, might fail"). Also lists what's already been tested and falsified, so effort isn't wasted
re-deriving dead ends.

---

## Tier 0 — Fixes & hygiene (hours, do regardless)

| # | What | How | Status |
|---|------|-----|--------|
| 0.1 | **Storm Replay parser bug** — By/Bz/Kp/density read wrong OMNI2 columns in `app.py` | Copy corrected indices from `main_phase.ipynb` | ✅ **Fixed** in `app.py` (`OMNI_COLS`/`OMNI_FILL`). ⚠️ 7 cached `data/storms/*.csv` files still contain stale values from the old parser — need to be deleted so they regenerate; pending go-ahead (irreversible delete) |
| 0.2 | **Real AE instead of imputed median** — live main-phase predictions are degraded today | Kyoto provisional AE / SuperMAG SML | ⏸️ **Parked.** Kyoto's provisional AE lags ~1 month (same as OMNI2/CDAW) — not usable live in any format, PNG or otherwise. SuperMAG SME/SML would work (near-real-time) but needs a free registered account + API key — deferred until later |
| 0.3 | **Bootstrap confidence intervals on all reported metrics** — only 552 test events; is a 0.1 nT difference even meaningful? | 1,000-resample bootstrap of test MAEs/AUC/accuracy, added as `main_phase.ipynb` Section 11 | ✅ **Done for Main-Phase.** Confirmed the model-zoo family comparisons below (see the "Falsified" section) were indeed inside the ±1.6 nT noise band. Also surfaced a bigger finding: **per-group breakdown** shows the blended 10.4 nT intensity MAE hides that `strong`/`severe_extreme` storms are off by 53–121 nT — see `docs/MAIN_PHASE.md`. CME/Model A/Model B not yet done (need heavier data reconstruction — CME has no saved fully-engineered feature CSV, Model A/B need OMNI2 resequencing) |
| 0.4 | **DONKI availability check** — 5 minutes, gates Tier 2's biggest CME item | `curl api.nasa.gov/DONKI/CME` | ✅ **Confirmed up and useful.** 378 CMEs in a 2-month test window; 53% have a linked ENLIL simulation (arrival time, Kp forecast, Earth-impact flag), 37% have source location, 24% have active region number. Unlocks 2.2 |

---

## Tier 1 — Quick wins on existing data (a day each)

| # | What | Status |
|---|------|--------|
| 1.1 | **Conformal prediction intervals** on Main-Phase intensity/duration | ✅ **Done.** CV-conformal, per severity group (5-fold out-of-fold residuals on train, pooled to an 80% quantile). Verified empirically on test rather than assumed: `minor_moderate` genuinely hits ~target coverage (77.4% vs 80%) and is marked reliable; `strong`/`severe_extreme` measured coverage is only 33–38% despite the theory — too few calibration events (145/27) — and are marked `reliable: False`, shown in the banner as "low-confidence" rather than a false guarantee. Saved into `data/main_phase_model.pkl` (`conformal_intervals` key), wired into the Storm Alert Banner, verified live against a real active storm. |
| 1.2 | **Probability calibration for CME classifier** (isotonic on a time-ordered calibration slice, `CalibratedClassifierCV`) | ❌ **Falsified.** Tested both CV-based (5-fold TimeSeriesSplit) and prefit (85/15 held-out slice) calibration, isotonic and sigmoid methods, 4 variants total. Brier score got *worse* in every variant (0.179→0.182-0.185), AUC flat or worse. The uncalibrated baseline's reliability table already tracks observed frequency reasonably closely per bin — GBM's own `predict_proba` isn't meaningfully miscalibrated here, and with only 756 test / ~190 positive events there's too little data for isotonic/Platt scaling to improve on it. Not adopted. |
| 1.3 | **Model A → probability reframe** — predict P(storm ≤ −50 nT within 6/12/24h) instead of regressing Dst it can't predict (+24h R² is currently negative) | ✅ **Done**, plus a follow-up correction. Found and fixed the same OMNI2 column-index bug already fixed elsewhere in this project — Model A's `model_a.ipynb` was training on the same wrong By/Bz/density columns, corrupting its most important feature (Bz). Reframed as a classifier + retrained on corrected data: **AUC 0.897 / 0.837 / 0.730** at +6h/+12h/+24h (recall 68.5%/64.0%/55.9%). **Follow-up finding**: retraining the *regression* variant on the same corrected data (not just the classifier) showed the "+24h R² is negative" ceiling was largely a data-corruption artifact, not an inherent limit — corrected-data regression R² is **0.534 / 0.369 / 0.179** at +6h/+12h/+24h (was 0.166/0.094/−0.053), a real and usable number after all. Both outputs are now shown together in the UI: Dst value as the headline metric, P(storm) as a small de-emphasized line underneath (per user request) — the probability remains the more validated number when the two disagree. Wired into `app.py` (both Model A cards, banner, and the Model A/B agreement check using probabilities) and `predict_and_store.py` (headless pipeline — `early_warning_6h` field semantics changed from Dst value to 0-1 probability, flagged in code for the downstream Supabase consumer). Artifacts: `data/model_a_classifier.pt` (classifier), `data/model_a.pt` (regression, corrected data, overwrites the old buggy-data checkpoint). |
| 1.4 | **Cheap unexplored features**: 27-day recurrence, Russell-McPherron day-of-year, time-since-last-storm, storm-count-past-27d | ❌ **Falsified.** Tested via the same ablation harness: AUC 0.938→0.941 (inside the ±0.04 bootstrap noise band), intensity MAE actually got *worse* (10.38→10.47 nT), duration MAE worse (5.12→5.29h). `recur_dst_27d` had the highest individual importance (0.037) but net effect across all 5 is flat-to-negative. Not added to production — see the Falsified section below. (Alfvén Mach / plasma beta were dropped from the batch before testing — 30–32% NaN, same problem as already-rejected `onset_temperature`/`onset_pc`.) |
| 1.5 | **Recovery-phase model** — the missing third of the storm lifecycle | ✅ **Done.** New `GradientBoostingRegressor` (`data/recovery_model.pkl`, `main_phase.ipynb` Section 12) predicts hours from observed peak to quiet (Dst ≥ −20 nT), using peak depth + post-peak Bz/speed + onset Kp/f10.7/AE. **Recovery-duration MAE 8.5h vs naive 16.3h** — a real, non-trivial improvement. Wired into the Storm Alert Banner ("est. recovery to quiet...") and persisted to `data/archive.json`. Full writeup: `docs/MAIN_PHASE.md` § Recovery-Phase Model. |
| 1.6 | **Kp/G-scale companion output** — map predicted Dst → expected Kp/G-level via empirical joint distribution, not a formula | 🔲 Not started |

---

## Tier 2 — New data sources (the real ceiling-breakers, days each)

| # | What | Target model | Why this is where the gains actually are |
|---|------|--------------|--------------------------------|
| 2.1 | **OMNI HRO 1-min/5-min + SYM-H** (same SPDF source as OMNI2) | Main-Phase, Model B | Hourly cadence is the binding constraint everywhere: onsets detected late, drop-rates quantized, `fh_*` features coarse. Sub-hourly = earlier fire + sharper features. **Biggest single dataset upgrade available.** |
| 2.2 | **DONKI** (if 0.4 says up): source AR longitude, half-angle, linked WSA-ENLIL arrival sims | CME | ⏸️ **Blocked, not falsified.** DONKI itself confirmed up and useful (Tier 0.4), but `DEMO_KEY`'s rate limit (10 req/hour) makes a real test infeasible — only 32/3,791 catalog events could even be matched to a fetched DONKI year, and only 13 had complete features (need 40+ minimum for any ablation signal). Needs a real registered NASA API key (free, ~1000 req/hour) to properly pull 2010–2026 and test. Not attempted further until that's available. |
| 2.3 🧪 | **SHARP magnetogram parameters** (SDO/HMI, free via JSOC — the standard flare-ML feature set) — match CME to source active region, pull field complexity/free-energy proxies | CME | Chirality/complexity of the source region is the closest ground-based proxy for eruption Bz orientation — the thing coronagraphs literally can't see. Speculative but physically well-motivated; the one big untried idea here. |
| 2.4 | **GOES magnetometer + SuperMAG indices, real-time** | Main-Phase onset detection | Sudden-commencement compression is visible in geostationary B-field minutes after shock arrival, before Dst responds → fires the main-phase model earlier than the Dst-crossing rule ever can. |
| 2.5 | **Ambient solar wind at CME launch** (join OMNI at eruption time) + drag-based transit correction | CME arrival | Standard drag-based-model physics; should beat the current 13.3h arrival MAE with zero new sources. |
| 2.6 🧪 | **STEREO-A beacon in-situ data** (when longitudinally useful) | CME | Samples some CMEs days before Earth arrival from a different vantage point; even a simple "STEREO-A saw a shock" boolean could help arrival/severity. Fragile availability — build as an optional feature. |
| 2.7 | **Pre-1963 great-storm augmentation** (Kyoto Dst back to 1957 + published Carrington-era catalogs) | Main-Phase severe tail | `severe_extreme` currently trains on only 27 events; even +15 real G4/G5 storms materially helps the group that matters most. |
| 2.8 | **Regional TEC** (SPDF `tec15min_igs`, 15-min full lat/lon grid, 1998–2026) | Main-Phase | ⚠️ **Tested, inconclusive — not adopted.** Promoted from a Tier 4 moonshot once real regional data was found (vs. the earlier falsified 2h global-mean CODE IONEX). Three variants tried (concurrent onset TEC, dusk-sector-narrowed, pre-onset precursor window) — all lean toward a small positive effect (TEC ranks #11–13 of 21 features, nonzero unlike the original's exact-zero), none clear statistical significance at available sample sizes (28% coverage, 233 test events). A real trained artifact exists (`data/main_phase_tec_model.pkl`) but isn't in production. Full writeup: `docs/MAIN_PHASE.md` § Follow-up: Regional TEC. |

---

## Tier 3 — Cross-model & training-method upgrades

| # | What | Why |
|---|------|-----|
| 3.1 | **CME → Main-Phase linkage** — when an onset falls within a pending CME's arrival window, inject that CME's speed/width/halo as duration features | Only pre-onset information that exists about post-onset Bz persistence; directly targets duration, the weakest number. |
| 3.2 | **Walk-forward CV** (5 expanding folds) replacing the single 80/20 split, for all tabular models; retrain the final artifact on everything | More honest estimates, and ~20% more training data in the final model — likely worth a real point of AUC by itself. |
| 3.3 🧪 | **Optuna hyperparameter search** (current grids are ~12 combos; give it 300 trials overnight per model) | Probably a small gain, but it's free compute, and the model-zoo experiment already shown that hyperparameters matter more than model family for this data. |
| 3.4 | **Asymmetric loss for severity** — under-predicting a storm should cost more than over-predicting | Ops-sensible: a missed G4 is worse than a false G2. Pinball/weighted loss on the existing GBMs, no new data needed. |
| 3.5 | **Storm-weighted retraining of Model B** — oversample/up-weight Dst < −100 windows; consider fine-tuning on cycle-25 data only, to check for drift | Storm MAE (16–25 nT) is Model B's real weakness, not quiet-time MAE where it already excels. |
| 3.6 🧪 | **Sequence model for Main-Phase on 1-min data** — a small TCN over the ±2h window around onset instead of hand-built features (only after 2.1 lands) | Hand features may be leaving sub-hourly shape information on the table. Model-family swaps on hourly tabular data are already proven exhausted (see Tier 5), so a genuinely different representation is the only ML lever left. |
| 3.7 🧪 | **Survival analysis for duration** — treat time-to-peak as a censored time-to-event variable (gradient-boosted Cox/AFT) instead of plain MSE regression | Duration is literally a time-to-event variable; the correct statistical framing might beat regression outright. Cheap to test with `scikit-survival`. |
| 3.8 | **Continuous validation harness** — a nightly script scores every archived prediction (`records/`, `archive.json`) against real OMNI2 outcomes once the data lands; a running skill dashboard in the app | ✅ **Done (v1).** `validate_predictions.py` scores every archived storm's onset-time prediction against the observed outcome recorded at archiving (intensity MAE, peak-time MAE) and writes `data/validation_report.json`; the About tab surfaces the running numbers with an explicit small-sample caveat (n=3 storms at launch). Archived CMEs are summarized but not yet outcome-scored — their archive entries store only the prediction, and n<10 is too small for a Dst cross-reference to mean anything; documented as the harness's known gap. Run manually or on a schedule (cron/GitHub Actions). |

---

## Tier 4 — Moonshots (only touch when bored; genuine research territory)

- 🧪 **CNN directly on LASCO/SDO images** — difference-image CME classification, bypassing catalog features entirely. Published approaches exist.
- 🧪 **Coronal dimming features from SDO/AIA** as an Earth-directedness signal.
- 🧪 **Muon/neutron monitor Forbush-decrease precursors** — hours of pre-shock warning latent in cosmic-ray data; exotic but real literature.
- 🧪 **HELCATS heliospheric-imager tracked CME kinematics** as mid-transit correction updates ("the CME is ahead/behind schedule").
- **Alert delivery** (webhook/email/Telegram when any probability crosses a threshold) — ✅ **Done (infrastructure).** `check_alert_thresholds()` + `send_alert()` in `predictor_core.py`, wired into `predict_and_store.py`. Posts a Slack-compatible JSON payload to `ALERT_WEBHOOK_URL` (works with Slack, Discord's Slack-mode, Zapier, or any custom endpoint); silently no-ops until that env var is configured. Thresholds: Model B ≥70% storm probability, Model A ≥60%, CME ≥50%, or an active main phase predicted ≤ −100 nT.

---

## ❌ Falsified — do not revisit without genuinely new data

These were tested empirically in this project and did not help. Re-testing them without a new data source or
framing is wasted effort:

- **Global-mean TEC** — `tec_anomaly` got zero feature importance; the physical signal is real but a global
  average washes it out (see `docs/MAIN_PHASE.md`).
- **X-ray flare feature beyond the existing toggle** — small severity-only gain, no probability-accuracy gain
  (see `docs/CME_XRAY_FLARE.md`).
- **Post-onset feature windows longer than 3h** — tested at 6h/12h/24h; the apparent improvement was target
  leakage (the window overlapping the storm's own minimum), not real signal.
- **Onset-time IMF feature variants** — 12 candidates ablated (clock angle, epsilon, jumps, AL/AU/PC,
  temperature, etc.) scored ≈0 importance or had prohibitive missing-data rates.
- **Tabular model family swaps/ensembles for the Main-Phase model** — GBM, XGBoost, LightGBM, RandomForest,
  HistGB, and soft-vote ensembles of all of them were benchmarked head-to-head on the identical chronological
  split. Best ensemble beat the current GBM by 0.10 nT intensity and *lost* 0.01h duration — differences inside
  noise on a 552-event test set. The current GradientBoosting classifier had the best standalone AUC of all six
  models tried. **Architecture is not the bottleneck for this model; data and features are.**
- **27-day recurrence / Russell-McPherron / storm-recurrence-stats features** (Tier 1.4) — AUC moved 0.938→0.941
  (inside bootstrap noise), intensity MAE got *worse* (10.38→10.47 nT), duration MAE got worse (5.12→5.29h).
  Onset-time feature space for this model appears genuinely exhausted; further gains need new data
  (sub-hourly cadence, CME linkage) rather than more onset-time engineering.

---

## Execution order (recommended sequencing)

```
Week 1:  0.1 → 0.4 → 0.2 → 0.3 → 1.4 (feature batch) → 1.3 → 1.1
Week 2:  2.1 (HRO/SYM-H — the big one) → re-run Main-Phase on 1-min data → 1.5 → 1.6
Week 3:  2.2 or 2.5 (depending on DONKI status) → 2.3 (SHARP) → 3.1 → 3.2
Always:  3.8 (validation harness) as soon as possible — it grades everything else
```

**Highest-confidence bets:** **2.1** (sub-hourly data — every model touches it) and **3.8** (validation
harness — makes all future work measurable, rather than assumed).

**Most interesting gamble:** **2.3** (SHARP source-region magnetics for the CME model) — no available proxy
for CME magnetic (Bz) orientation is good, but this is the least-bad one that's actually obtainable for free.
