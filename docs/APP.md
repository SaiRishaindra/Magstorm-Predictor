# Streamlit Dashboard — App Guide 🛰

A complete reference for every element displayed in `app.py` — where the data comes from, how it is computed, and what it means.

> **⚠️ Partially outdated.** This guide predates the app's reorganization into 6 tabs
> (Live Dashboard · Storm Replay · CME Watch · Archive · Altitude Impact · About) — e.g. it
> still describes Storm Replay as a sidebar panel. The math and data-source explanations below
> remain accurate; for the current layout and the newer features (unified threat board,
> altitude-impact panel, running production accuracy), see the README and the in-app **About** tab.

---

## Table of Contents

- [How the App Works](#how-the-app-works)
- [Data Sources](#data-sources)
- [Current Conditions](#current-conditions)
  - [Dst (now)](#dst-now)
  - [IMF Bz](#imf-bz)
  - [SW Speed](#sw-speed)
  - [SW Density](#sw-density)
  - [VBs](#vbs)
- [Dst Forecast](#dst-forecast)
- [Charts](#charts)
  - [Dst Index — Observed & Forecast](#dst-index--observed--forecast)
  - [IMF Bz](#imf-bz-chart)
  - [Solar Wind Speed](#solar-wind-speed)
  - [VBs Coupling Function](#vbs-coupling-function)
- [Model Accuracy](#model-accuracy)
  - [MAE](#mae)
  - [RMSE](#rmse)
  - [R²](#r)
  - [Storm MAE](#storm-mae)
  - [Precision](#precision)
  - [Recall](#recall)
  - [F1 Score](#f1-score)
- [Storm Scale Reference](#storm-scale-reference)
- [Storm Replay](#storm-replay)
- [Refresh & Caching](#refresh--caching)

---

## How the App Works

```
NOAA SWPC (live API)          data/storm_model.pt
       │                              │
       ▼                              ▼
  Fetch 4 endpoints            Load LSTM weights
  IMF / Plasma / Dst / Kp      + scalers (once)
       │                              │
       ▼                              │
  Parse + resample to 1h             │
  Engineer 17 features  ─────────────┘
       │
       ▼
  Run model on last 24h window
       │
       ▼
  Predicted Dst at +1h, +3h, +6h
       │
       ▼
  Display in dashboard
```

- Live data is fetched from **4 NOAA endpoints** in parallel on startup (IMF, Plasma, Dst, Kp)
- The model is loaded **once** from disk and stays in memory — it never retrains
- Everything refreshes automatically every **5 minutes**
- Kp values are fetched from NOAA and clipped to the 0–9 scale (OMNI2 stores Kp×10 internally)

---

## Data Sources

| Data | Source | Updates |
|---|---|---|
| IMF Bz, Bt, By | NOAA `products/solar-wind/mag-1-day.json` | Every 1 min |
| SW Speed, Density, Pressure | NOAA `products/solar-wind/plasma-1-day.json` | Every 1 min |
| Dst index | NOAA `json/geospace/geospace_dst_7_day.json` | Every 1 min |
| Kp index | NOAA `json/planetary_k_index_1m.json` | Every 1 min |
| Model weights | `data/storm_model.pt` (local file) | Never (static) |
| Accuracy numbers | Hardcoded in `app.py` | Never (static) |
| Historical storm data | `data/storms/*.csv` → NASA SPDF fallback | Cached 1h |

All four NOAA endpoints are fetched in parallel and resampled to a **1-hour grid** before being merged into a single dataframe.

> **Kp scaling note:** OMNI2 stores Kp×10 (range 0–90). The app and model both expect 0–9, so all Kp values are divided by 10 after fetching.

---

## Current Conditions

The top row shows the **most recent hourly value** from the merged NOAA dataframe — i.e. what conditions look like right now.

---

### Dst (now)

**Source:** `json/geospace/geospace_dst_7_day.json` → last value after 1h resampling

**What it is:** The Disturbance Storm Time index, measured in nanotesla (nT). It measures how much the Earth's magnetic field has been compressed and distorted by incoming solar wind. More negative = stronger storm.

**What it implies:**

| Value | Meaning |
|---|---|
| > -30 nT | Quiet — no storm |
| -30 to -50 nT | Weak storm beginning |
| -50 to -100 nT | Moderate storm |
| -100 to -200 nT | Intense storm |
| < -200 nT | Extreme storm |

The **color-coded badge** below the value (Quiet / Weak / Moderate / Intense / Extreme) gives an instant visual read of the current storm level.

---

### IMF Bz

**Source:** `products/solar-wind/mag-1-day.json` → `Bz` column → last hourly value

**What it is:** The north-south component of the Interplanetary Magnetic Field (IMF), in nT.

**What it implies:**
- **Negative Bz (southward)** — the IMF is pointing south, which allows it to reconnect with Earth's magnetic field and pump energy into the magnetosphere. This is the **primary driver of geomagnetic storms**. The more negative, the faster Dst drops.
- **Positive Bz (northward)** — IMF pointing north, reconnection is blocked, conditions stay quiet.

A sudden sharp drop to -10 nT or lower is an early warning sign of an incoming storm.

---

### SW Speed

**Source:** `products/solar-wind/plasma-1-day.json` → `speed` column → last hourly value

**What it is:** The speed of the solar wind stream hitting Earth, in km/s.

**What it implies:**
- Normal solar wind: **300–500 km/s**
- High-speed stream or CME: **500–800 km/s**
- Extreme CME: **> 800 km/s**

Speed alone doesn't cause storms — it amplifies the effect of southward Bz. A fast solar wind with southward Bz is the most dangerous combination (captured by the VBs metric).

---

### SW Density

**Source:** `products/solar-wind/plasma-1-day.json` → `density` column → last hourly value

**What it is:** The number of protons per cubic centimetre (n/cc) in the solar wind.

**What it implies:**
- Normal: **1–10 n/cc**
- High density: **> 10 n/cc** — can compress the magnetosphere and cause a sudden commencement (sharp spike in Dst before it drops)
- A sudden density spike often precedes the main storm phase

---

### VBs

**Source:** Computed from NOAA data — `speed × Bz_neg / 1000`

**What it is:** The solar wind-magnetosphere coupling function, in mV/m. It combines solar wind speed and southward Bz into a single number representing the rate of energy being pumped into the magnetosphere.

**Formula:** `VBs = speed (km/s) × |Bz| (when Bz < 0) / 1000`

**What it implies:**

| Value | Meaning |
|---|---|
| < 1 mV/m | Quiet — little to no energy input |
| 1–3 mV/m | Active — storm development possible |
| > 3 mV/m | Strong driving — storm intensification likely |

> **Why it shows near zero during quiet times:** VBs is zero whenever Bz is positive or near zero. This is correct and expected — it means the magnetosphere is not being driven. It is not a data error.

---

## Dst Forecast

**Source:** LSTM model (`data/storm_model.pt`) run on the last 24 hours of NOAA data

**How it works:**
1. The last 24 hourly records are taken from the merged NOAA dataframe
2. All 17 features are scaled using the same `RobustScaler` used during training
3. The scaled window is passed through the LSTM → attention → FC head
4. Output is inverse-transformed back to nT

**Three forecast values are produced:**

| Forecast | What it means |
|---|---|
| +1h | Predicted Dst 1 hour from now |
| +3h | Predicted Dst 3 hours from now |
| +6h | Predicted Dst 6 hours from now |

Each value gets the same color-coded storm badge as the current Dst. If the badge is changing from Quiet → Moderate across +1h → +6h, a storm is expected to develop.

---

## Charts

All charts show the **last 24–48 hours** of live NOAA data on the x-axis (UTC time).

---

### Dst Index — Observed & Forecast

**Source:** Observed line from NOAA Dst endpoint. Forecast dots from model output.

**What to look for:**
- **Blue line** — observed Dst over the last 24–48h
- **Yellow dashed line + dots** — model forecast at +1h, +3h, +6h
- **White vertical dashed line** — marks "now"
- **Yellow dotted horizontal line at -50 nT** — moderate storm threshold
- **Red dotted horizontal line at -100 nT** — intense storm threshold

If the yellow forecast dots are trending downward and crossing the threshold lines, a storm is predicted.

---

### IMF Bz Chart

**Source:** NOAA `mag-1-day.json` → `Bz` column, hourly resampled

**What to look for:**
- **Red fill (below zero)** — southward Bz, actively driving the magnetosphere
- **Green fill (above zero)** — northward Bz, quiet conditions
- A sustained period of red fill (Bz < -5 nT for several hours) almost always precedes a storm

---

### Solar Wind Speed

**Source:** NOAA `plasma-1-day.json` → `speed` column, hourly resampled

**What to look for:**
- **Purple fill** — solar wind speed over time
- **Yellow dotted line at 500 km/s** — above this is considered high-speed solar wind
- A sudden sharp jump in speed (CME arrival) combined with negative Bz is the classic storm trigger

---

### VBs Coupling Function

**Source:** Computed from NOAA data — `speed × |Bz_neg| / 1000`

**What to look for:**
- **Orange fill** — VBs over time
- **Yellow dotted line at 1 mV/m** — active driving threshold
- **Red dotted line at 3 mV/m** — strong driving threshold
- The chart always shows at least 0–1.5 mV/m on the y-axis so a flat line during quiet periods is clearly "quiet" and not a display error
- VBs spikes are the clearest early indicator of storm onset — often rises before Dst starts dropping

---

## Model Accuracy

These numbers are **static** — computed once on the test set (2020–2026) in `storm_prediction_v2.ipynb` and hardcoded into the app. They do not change when you refresh.

---

### MAE

**Mean Absolute Error** — the average prediction error in nT across all test hours.

Lower is better. A MAE of 2.8 nT at +1h means on average the model is wrong by 2.8 nT.

---

### RMSE

**Root Mean Squared Error** — similar to MAE but penalises large errors more heavily.

Higher than MAE always. If RMSE is much larger than MAE it means the model makes occasional large errors (e.g. on extreme storms).

---

### R²

**Coefficient of Determination** — how much of the variance in Dst the model explains.

- `1.0` = perfect predictions
- `0.0` = no better than predicting the mean
- `0.948` at +1h means the model explains 94.8% of the variance in Dst

---

### Storm MAE

MAE computed **only on hours where actual Dst < -50 nT** (storm hours).

This is the most important metric for this application. A model can have low overall MAE by being good at quiet hours (85% of the data) while being terrible at storms. Storm MAE tells you how accurate it is when it actually matters.

---

### Precision

**Of all the hours the model predicted as a storm (Dst < -50 nT), what fraction were actually storms?**

Low precision = too many false alarms.

---

### Recall

**Of all the actual storm hours, what fraction did the model correctly predict as storms?**

Low recall = missing real storms. In space weather forecasting, **recall is more critical than precision** — missing a real storm is worse than a false alarm.

---

### F1 Score

The harmonic mean of Precision and Recall. Ranges from 0 to 1.

- `1.0` = perfect
- `0.883` at +1h = strong storm detection performance
- F1 drops as the forecast horizon increases because predicting 6 hours ahead is inherently harder

---

## Storm Replay

The sidebar includes a **Storm Replay** panel that lets you animate any of the 8 historical storms and watch the model's forecasts trace alongside the actual Dst.

### How it works

1. Select a storm from the dropdown
2. Press **▶ Play** — the chart advances one hour per frame
3. Use the **Slow / Normal / Fast** radio buttons to control speed

### What's shown on the replay chart

| Element | Description |
|---|---|
| Faint grey line | Full actual Dst for the storm (background reference) |
| Solid white line | Observed Dst up to the current replay step |
| Amber dashed line | Model +1h forecast trail |
| Orange dashed line | Model +3h forecast trail |
| Red dashed line | Model +6h forecast trail |
| Green diamonds | Ground truth Dst at the forecast horizon (what the model was aiming for) |
| Orange vertical line | Current replay position |

### Available storms

| Storm | Peak Dst | G-Scale |
|---|---|---|
| May 2024 — Carrington-class | ≈ −412 nT | G5 |
| Halloween 2003 | ≈ −353 nT | G5 |
| St. Patrick's Day 2015 | ≈ −222 nT | G4 |
| September 2017 | ≈ −142 nT | G3 |
| August 2018 | ≈ −174 nT | G3 |
| August 2011 | ≈ −113 nT | G3 |
| November 2017 | ≈ −123 nT | G3 |
| June 2026 | TBD | G3 |

### Data loading for storm replay

- If a cached CSV exists in `data/storms/`, it is used directly
- Otherwise the app fetches the relevant yearly OMNI2 file from NASA SPDF (`omni2_{year}.dat`) and parses it on the fly
- June 2026 data is unavailable because NASA SPDF has a processing lag of 1–3 months; a clear error message is shown

---

## Storm Scale Reference

The collapsible reference at the bottom maps Dst values to the NOAA geomagnetic storm G-scale:

| Level | Dst | Real-world effects |
|---|---|---|
| Quiet | > -30 nT | No impact |
| Weak G1 | -30 to -50 nT | Minor power grid fluctuations, aurora at high latitudes |
| Moderate G2 | -50 to -100 nT | HF radio disruption, power system alerts |
| Intense G3 | -100 to -200 nT | Voltage corrections needed, satellite drag increases, aurora at mid-latitudes |
| Extreme G4+ | < -200 nT | Widespread power outages, GPS failure, aurora visible at low latitudes |

---

## Refresh & Caching

| What | Behaviour |
|---|---|
| NOAA live data | Cached for **5 minutes** — fetched fresh after cache expires |
| Model weights | Cached **permanently** for the session — loaded once, never reloaded |
| Accuracy numbers | **Never changes** — hardcoded from notebook results |
| Forecast values | Recomputed every time live data refreshes (every 5 min) |
| Storm CSV cache | Cached permanently in `data/storms/` across sessions |
| NASA SPDF yearly files | Cached for **1 hour** in memory when CSV is missing |

To change the refresh interval find this line in `app.py`:

```python
@st.cache_data(ttl=300)  # 300 seconds = 5 minutes
```

Change `300` to any value in seconds. Going below `60` is not useful since NOAA themselves update every minute.
