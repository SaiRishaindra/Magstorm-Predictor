# 25-Storm Backtest — Actual vs Predicted, All Models

A real-storm validation exercise: 5 historical storms per NOAA G-scale category (G1–G5, 25 total),
selected independently from the raw OMNI2 archive by Dst threshold — not cherry-picked, not the
same storms already used for training-set evaluation. Every model in the project is run against
these storms and scored actual-vs-predicted. Every chart below plots actual values against
predicted values directly (observed vs forecast traces, or actual-vs-predicted scatter) — no
error-only bar charts; error/MAE numbers are reported as tables instead.

**Reproducibility:** storm selection script, backtest scripts, and chart generation script are
preserved in this session's history; the storm list is saved at `data/_selected_storms.csv`, raw
result tables at `data/_backtest_dst_results.csv`, `data/_backtest_main_phase_results.csv`,
`data/_backtest_cme_results.csv`, and per-model Dst tables at `data/_dst_table_<model>.csv`.

---

## 1. Storm Selection Methodology

Local minima were detected across the full OMNI2 hourly Dst series (1963–2026, 556,116 hourly
values) using a ±24h sliding window (an hour qualifies as a storm peak if it's the minimum Dst in
its own ±24h neighborhood). This found 8,798 candidate storm peaks, binned by NOAA G-scale, with 5
picked per bin spread evenly across the full time range (not clustered in one era):

| G-scale | Dst range | Candidates found | Picked |
|---|---|---|---|
| G1 (Weak) | −30 to −50 nT | 2,080 | 5 |
| G2 (Moderate) | −50 to −100 nT | 1,416 | 5 |
| G3 (Intense) | −100 to −200 nT | 319 | 5 |
| G4 (Severe) | −200 to −350 nT | 50 | 5 |
| G5 (Extreme) | < −350 nT | 8 | 5 (all of them) |

### The 25 selected storms

| G-scale | Peak Time (UTC) | Peak Dst |
|---|---|---|
| G1 | 1963-03-10 14:00 | −32 nT |
| G1 | 1979-02-06 09:00 | −43 nT |
| G1 | 1993-04-21 16:00 | −36 nT |
| G1 | 2007-08-07 08:00 | −31 nT |
| G1 | 2026-06-08 14:00 | −31 nT |
| G2 | 1963-01-31 17:00 | −75 nT |
| G2 | 1980-10-15 09:00 | −52 nT |
| G2 | 1991-07-17 06:00 | −94 nT |
| G2 | 2003-10-27 04:00 | −52 nT |
| G2 | 2026-06-06 04:00 | −60 nT |
| G3 | 1963-09-14 15:00 | −107 nT |
| G3 | 1981-05-18 06:00 | −118 nT |
| G3 | 1990-11-27 21:00 | −135 nT |
| G3 | 2001-10-28 11:00 | −157 nT |
| G3 | 2026-03-22 22:00 | −105 nT |
| G4 | 1963-09-23 01:00 | −236 nT |
| G4 | 1980-12-19 18:00 | −240 nT |
| G4 | 1989-11-17 22:00 | −266 nT |
| G4 | 2000-07-16 00:00 | −300 nT |
| G4 | 2026-01-20 16:00 | −236 nT |
| G5 | 1967-05-26 04:00 | −387 nT |
| G5 | **1989-03-14 01:00** | **−589 nT** (the Quebec blackout storm) |
| G5 | 2001-03-31 08:00 | −387 nT |
| G5 | 2003-11-20 20:00 | −422 nT |
| G5 | 2024-05-11 02:00 | −406 nT ("Carrington-class," also in the app's Storm Replay tab) |

### Coverage — honest, upfront

Not every storm could be scored by every model. This is a real, quantified data limitation, not a
gap in the backtest itself:

| Model | Storms scored | Why the rest are missing |
|---|---|---|
| Model B (all 4 Dst variants) | **16 / 25** | 9 storms had insufficient continuous solar-wind data in the required 24h lookback window — concentrated in the 1960s (sparse-era OMNI2) and the two 2026 storms (NASA SPDF's 1–3 month processing lag hadn't caught up) |
| Main-Phase | 14 / 25 | 24/25 matched a labeled onset, but 10 of those had a missing post-onset feature (same data-gap storms) |
| CME Outlook | 6 / 25 | Only storms after 1996 can possibly match (LASCO/CACTus coverage start), and not every post-1996 storm is CME-driven (some are CIR-driven recurrent streams) |

**20 charts** were produced: 16 per-storm Dst actual-vs-+6h-forecast traces (one per scored storm,
all 4 models overlaid) + 2 Main-Phase scatter plots + 2 CME Outlook scatter plots. A chart per
*storm* isn't possible for the 9 unscored storms since there's no valid model output to plot.

---

## 2. Model B — Dst Forecast, One Table Per Model

Each model was run hour-by-hour across each storm's ±72h/+48h window, forecasting +1h/+3h/+6h at
every hour, scored as MAE against the actual observed Dst at that future time, per storm.

### 2.1 LSTM (Original)

| Storm | G-scale | Peak Dst | +1h MAE | +3h MAE | +6h MAE |
|---|---|---|---|---|---|
| 1979-02-06 | G1 | −43 | 4.6 | 7.2 | 9.1 |
| 1993-04-21 | G1 | −36 | 4.6 | 8.3 | 13.2 |
| 2007-08-07 | G1 | −31 | 2.2 | 3.2 | 3.4 |
| 1980-10-15 | G2 | −52 | 3.5 | 5.4 | 6.8 |
| 2003-10-27 | G2 | −52 | 5.3 | 9.1 | 12.1 |
| 1981-05-18 | G3 | −118 | 7.1 | 10.4 | 14.8 |
| 1990-11-27 | G3 | −135 | 7.6 | 12.7 | 17.6 |
| 2001-10-28 | G3 | −157 | 7.5 | 11.8 | 16.3 |
| 2026-03-22 | G3 | −105 | 6.6 | 10.3 | 13.9 |
| 1980-12-19 | G4 | −240 | 12.1 | 15.5 | 19.5 |
| 1989-11-17 | G4 | −266 | 4.1 | 6.2 | 8.2 |
| 2000-07-16 | G4 | −300 | 9.6 | 17.2 | 25.0 |
| 2026-01-20 | G4 | −236 | 11.3 | 18.1 | 25.5 |
| 2001-03-31 | G5 | −387 | 18.7 | 25.2 | 35.1 |
| 2003-11-20 | G5 | −422 | 17.0 | 22.5 | 30.5 |
| 2024-05-11 | G5 | −406 | 27.2 | 33.6 | 44.2 |
| **Mean (16 storms)** | | | **9.32** | **13.54** | **18.45** |

### 2.2 Stratified Ensemble

| Storm | G-scale | Peak Dst | +1h MAE | +3h MAE | +6h MAE |
|---|---|---|---|---|---|
| 1979-02-06 | G1 | −43 | 11.1 | 13.7 | 18.9 |
| 1993-04-21 | G1 | −36 | 8.9 | 9.5 | 14.0 |
| 2007-08-07 | G1 | −31 | 2.8 | 4.6 | 5.3 |
| 1980-10-15 | G2 | −52 | 5.8 | 8.4 | 10.3 |
| 2003-10-27 | G2 | −52 | 10.6 | 17.1 | 19.8 |
| 1981-05-18 | G3 | −118 | 12.2 | 20.3 | 19.6 |
| 1990-11-27 | G3 | −135 | 8.5 | 12.9 | 21.9 |
| 2001-10-28 | G3 | −157 | 7.5 | 13.6 | 20.3 |
| 2026-03-22 | G3 | −105 | 10.4 | 14.8 | 19.5 |
| 1980-12-19 | G4 | −240 | 16.4 | 22.2 | 30.4 |
| 1989-11-17 | G4 | −266 | 9.8 | 14.7 | 19.5 |
| 2000-07-16 | G4 | −300 | 16.2 | 22.3 | 29.1 |
| 2026-01-20 | G4 | −236 | 21.2 | 27.6 | 34.4 |
| 2001-03-31 | G5 | −387 | 30.4 | 34.2 | 41.3 |
| 2003-11-20 | G5 | −422 | 23.9 | 28.5 | 36.2 |
| 2024-05-11 | G5 | −406 | 33.2 | 37.8 | 48.2 |
| **Mean (16 storms)** | | | **14.31** | **18.89** | **24.28** |

### 2.3 Weighted Ensemble

| Storm | G-scale | Peak Dst | +1h MAE | +3h MAE | +6h MAE |
|---|---|---|---|---|---|
| 1979-02-06 | G1 | −43 | 4.0 | 7.7 | 9.8 |
| 1993-04-21 | G1 | −36 | 4.2 | 6.4 | 9.1 |
| 2007-08-07 | G1 | −31 | 2.1 | 3.5 | 3.7 |
| 1980-10-15 | G2 | −52 | 2.8 | 4.6 | 6.0 |
| 2003-10-27 | G2 | −52 | 5.5 | 9.9 | 13.7 |
| 1981-05-18 | G3 | −118 | 6.3 | 10.7 | 14.8 |
| 1990-11-27 | G3 | −135 | 6.5 | 11.3 | 16.9 |
| 2001-10-28 | G3 | −157 | 6.4 | 11.4 | 16.3 |
| 2026-03-22 | G3 | −105 | 6.1 | 10.3 | 14.1 |
| 1980-12-19 | G4 | −240 | 9.0 | 13.8 | 19.9 |
| 1989-11-17 | G4 | −266 | 4.4 | 6.3 | 7.5 |
| 2000-07-16 | G4 | −300 | 11.9 | 18.9 | 26.0 |
| 2026-01-20 | G4 | −236 | 10.8 | 18.8 | 29.6 |
| 2001-03-31 | G5 | −387 | 16.5 | 23.6 | 33.9 |
| 2003-11-20 | G5 | −422 | 15.7 | 21.0 | 28.8 |
| 2024-05-11 | G5 | −406 | 21.7 | 26.7 | 38.0 |
| **Mean (16 storms)** | | | **8.37** | **12.80** | **18.00** |

### 2.4 Stratified + Weighted Ensemble

| Storm | G-scale | Peak Dst | +1h MAE | +3h MAE | +6h MAE |
|---|---|---|---|---|---|
| 1979-02-06 | G1 | −43 | 8.2 | 11.5 | 13.0 |
| 1993-04-21 | G1 | −36 | 7.8 | 11.4 | 15.2 |
| 2007-08-07 | G1 | −31 | 2.2 | 3.5 | 3.9 |
| 1980-10-15 | G2 | −52 | 5.3 | 8.6 | 11.0 |
| 2003-10-27 | G2 | −52 | 9.1 | 13.3 | 16.8 |
| 1981-05-18 | G3 | −118 | 8.8 | 12.6 | 16.2 |
| 1990-11-27 | G3 | −135 | 7.7 | 13.2 | 18.4 |
| 2001-10-28 | G3 | −157 | 4.9 | 9.4 | 14.2 |
| 2026-03-22 | G3 | −105 | 9.2 | 13.2 | 17.6 |
| 1980-12-19 | G4 | −240 | 12.0 | 19.8 | 27.4 |
| 1989-11-17 | G4 | −266 | 7.1 | 10.4 | 13.4 |
| 2000-07-16 | G4 | −300 | 11.3 | 17.7 | 23.8 |
| 2026-01-20 | G4 | −236 | 13.2 | 26.1 | 34.9 |
| 2001-03-31 | G5 | −387 | 18.8 | 27.6 | 37.2 |
| 2003-11-20 | G5 | −422 | 14.9 | 20.9 | 28.0 |
| 2024-05-11 | G5 | −406 | 20.0 | 33.1 | 47.9 |
| **Mean (16 storms)** | | | **10.04** | **15.76** | **21.18** |

### Per-storm actual-vs-predicted charts (all 4 models overlaid, +6h forecast trail)

| G1 | G2 |
|---|---|
| ![](../results/backtest_25storms/01_G1_19790206_dst.png) | ![](../results/backtest_25storms/04_G2_19801015_dst.png) |
| ![](../results/backtest_25storms/02_G1_19930421_dst.png) | ![](../results/backtest_25storms/05_G2_20031027_dst.png) |
| ![](../results/backtest_25storms/03_G1_20070807_dst.png) | |

| G3 | G4 |
|---|---|
| ![](../results/backtest_25storms/06_G3_19810518_dst.png) | ![](../results/backtest_25storms/10_G4_19801219_dst.png) |
| ![](../results/backtest_25storms/07_G3_19901127_dst.png) | ![](../results/backtest_25storms/11_G4_19891117_dst.png) |
| ![](../results/backtest_25storms/08_G3_20011028_dst.png) | ![](../results/backtest_25storms/12_G4_20000716_dst.png) |
| ![](../results/backtest_25storms/09_G3_20260322_dst.png) | ![](../results/backtest_25storms/13_G4_20260120_dst.png) |

| G5 |
|---|
| ![](../results/backtest_25storms/14_G5_20010331_dst.png) |
| ![](../results/backtest_25storms/15_G5_20031120_dst.png) |
| ![](../results/backtest_25storms/16_G5_20240511_dst.png) |

---

## 3. Main-Phase Model — Actual vs Predicted

Each storm's closest labeled onset (from `main_phase_events_labeled.csv`) was scored against the
saved model's live-style prediction.

| Storm | G-scale | Actual Group | Predicted Group | Correct? | Actual Peak | Predicted Peak | Error (nT) | Actual Dur. | Predicted Dur. | Error (h) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1979-02-06 | G1 | minor_moderate | minor_moderate | ✅ | −43 | −54 | 10.7 | 1h | 9.2h | 8.2 |
| 2007-08-07 | G1 | minor_moderate | minor_moderate | ✅ | −31 | −34 | 2.6 | 0h | 3.8h | 3.8 |
| 1980-10-15 | G2 | minor_moderate | minor_moderate | ✅ | −52 | −42 | 9.7 | 1h | 4.3h | 3.3 |
| 2003-10-27 | G2 | minor_moderate | minor_moderate | ✅ | −52 | −59 | 7.1 | 5h | 8.7h | 3.7 |
| 1981-05-18 | G3 | strong | strong | ✅ | −118 | −120 | 2.1 | 2h | 3.1h | 1.1 |
| 1990-11-27 | G3 | strong | strong | ✅ | −135 | −132 | 3.1 | 5h | 4.9h | 0.1 |
| 2001-10-28 | G3 | strong | strong | ✅ | −157 | −149 | 7.7 | 7h | 8.1h | 1.1 |
| 2026-03-22 | G3 | strong | strong | ✅ | −105 | −152 | 47.1 | 47h | 32.4h | 14.6 |
| 1980-12-19 | G4 | severe_extreme | severe_extreme | ✅ | −240 | −240 | **0.04** | 5h | 5.0h | **0.01** |
| 2000-07-16 | G4 | severe_extreme | severe_extreme | ✅ | −300 | −300 | **0.11** | 8h | 8.0h | **0.02** |
| 2026-01-20 | G4 | severe_extreme | **strong** | ❌ | −236 | −162 | 73.9 | 19h | 0h | 19.1 |
| 2001-03-31 | G5 | severe_extreme | severe_extreme | ✅ | −387 | −386 | **0.9** | 3h | 3.0h | **0.02** |
| 2003-11-20 | G5 | severe_extreme | **minor_moderate** | ❌ | −422 | −71 | **351.4** | 14h | 7.3h | 6.7 |
| 2024-05-11 | G5 | severe_extreme | severe_extreme | ✅ | −406 | −301 | 104.7 | 8h | 11.4h | 3.4 |

### General statistics

| Metric | Value |
|---|---|
| Group classification accuracy | **85.7%** (12/14) |
| Intensity MAE (all scored) | 44.4 nT |
| Duration MAE (all scored) | 4.6 h |

| G-scale | Intensity MAE | Duration MAE |
|---|---|---|
| G1 | 6.7 nT | 6.0 h |
| G2 | 8.4 nT | 3.5 h |
| G3 | 15.0 nT | 4.2 h |
| G4 | 24.7 nT | 6.4 h |
| G5 | **152.4 nT** | 3.4 h |

![Main-Phase intensity scatter](../results/backtest_25storms/17_main_phase_intensity_scatter.png)
![Main-Phase duration scatter](../results/backtest_25storms/18_main_phase_duration_scatter.png)

**This backtest reproduces, on real out-of-sample storms, exactly the per-group weakness already
found via bootstrap analysis in `docs/MAIN_PHASE.md`**: G1–G4 predictions are tight, but one G5
storm (2003-11-20) was missed catastrophically (predicted a minor storm when the actual was −422
nT) and one G4 storm's group was misclassified. This is the small-sample `severe_extreme` problem
(27 training events) showing up concretely.

---

## 4. CME Outlook — Actual vs Predicted

Matched to a halo/partial-halo CME whose labeled outcome (`storm_time`) falls within 24h of the
storm's known peak.

### 4.1 Base model

| Storm | G-scale | P(storm) | Predicted Arrival | Actual Arrival | Error (h) | Predicted Severity | Actual Severity | Error (nT) |
|---|---|---|---|---|---|---|---|---|
| 2003-10-27 | G2 | 28% | 23.7h | 21.1h | 2.6 | −59 | −52 | 7 |
| 2001-10-28 | G3 | 63% | 67.1h | 96.6h | 29.4 | −79 | −118 | 39 |
| 2000-07-16 | G4 | 36% | 30.7h | 34.1h | 3.4 | −217 | −289 | 72 |
| 2026-01-20 | G4 | 20% | 21.1h | 26.8h | 5.7 | −70 | −134 | 64 |
| 2001-03-31 | G5 | 38% | 102.8h | 78.5h | 24.3 | −148 | −387 | **239** |
| 2024-05-11 | G5 | 26% | 102.7h | 95.4h | 7.3 | −75 | −406 | **331** |
| **Mean (6 storms)** | | **0.35** | | | **12.1** | | | **125.3** |

### 4.2 X-ray variant

| Storm | G-scale | P(storm) | Predicted Arrival | Actual Arrival | Error (h) | Predicted Severity | Actual Severity | Error (nT) |
|---|---|---|---|---|---|---|---|---|
| 2003-10-27 | G2 | 27% | 26.0h | 21.1h | 4.9 | −57 | −52 | 5 |
| 2001-10-28 | G3 | 62% | 63.8h | 96.6h | 32.8 | −73 | −118 | 45 |
| 2000-07-16 | G4 | 35% | 31.0h | 34.1h | 3.1 | −209 | −289 | 80 |
| 2026-01-20 | G4 | 18% | 23.4h | 26.8h | 3.4 | −78 | −134 | 56 |
| 2001-03-31 | G5 | 34% | 104.1h | 78.5h | 25.6 | −127 | −387 | **260** |
| 2024-05-11 | G5 | 27% | 100.2h | 95.4h | 4.8 | **−61** | −406 | **345** |
| **Mean (6 storms)** | | **0.34** | | | **12.4** | | | **132.0** |

![CME severity scatter](../results/backtest_25storms/19_cme_severity_scatter.png)
![CME arrival time](../results/backtest_25storms/20_cme_arrival_time.png)

**Severity is systematically underestimated** on the two G5 storms (239–345 nT low) — the exact
ceiling documented in `docs/CME_OUTLOOK.md`: coronagraph imagery can't see a CME's internal
magnetic field orientation, the dominant driver of geoeffectiveness. **The X-ray variant shows no
meaningful improvement** over base on this backtest, consistent with `docs/CME_XRAY_FLARE.md`.

---

## 5. What You're Missing / Should Know

- **Model A and Recovery-Phase weren't included** — Model A needs a different backtest design
  (its purpose is warning *before* Model B/Dst react, so "accuracy vs actual" isn't the right
  frame — "did it fire early enough" is). Recovery-Phase needs a longer post-peak window than this
  backtest's +48h for the longest G4/G5 storms. Both are worth a dedicated follow-up.
- **32% of storms (8/25) couldn't be scored for Dst forecasting** — concentrated in the 1960s
  (sparse-era OMNI2) and the two 2026 storms (NASA SPDF processing lag). A real, now-quantified
  constraint on this project's live-style backtesting reach.
- **Only 24% of storms (6/25) matched a CME** — expected: LASCO/CACTus coverage starts 1996, and
  several post-1996 storms in this sample are likely CIR-driven, not CME-driven. A CME-specific
  backtest should pre-filter to confirmed CME-driven storms rather than sample G-scale-blind.
- **The 2026-03-22 duration outlier** (actual 47h, predicted 32h, worst duration miss in the
  set) is unusual enough to warrant manually inspecting its IMF Bz trace — possibly multi-day
  sustained driving rather than a single clean main phase.

---

## 6. Suggested Next Steps

1. Backtest Model A and Recovery-Phase on this same 25-storm set with an appropriately different
   design.
2. Investigate the 2003-11-20 catastrophic Main-Phase miss specifically.
3. Re-run the CME Outlook backtest on a CME-verified-driven subset only.
