import json
import math
import pickle
import time
import warnings
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import torch
import torch.nn as nn
from streamlit_autorefresh import st_autorefresh

warnings.filterwarnings('ignore')

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Geomagnetic Storm Predictor',
    page_icon='🛰',
    layout='wide',
)

# ── Routing thresholds ────────────────────────────────────────────────────────
QUIET_THRESHOLD    = -50
MODERATE_THRESHOLD = -100

# Dst threshold that counts as "a storm" for probability-of-occurrence estimates
# (matches the Weak/Quiet boundary in storm_label()).
STORM_THRESHOLD = -30
VBS_MODERATE = 1.0
VBS_INTENSE  = 3.0
BZ_MODERATE  = -8.0
BZ_INTENSE   = -15.0

DATA   = Path('data')
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Model B — full feature set (+1h/+3h/+6h)
FEATURE_COLS = [
    'Bz', 'Bt', 'By', 'speed', 'density', 'pressure',
    'Bz_neg', 'VBs', 'dp_dt', 'dDst_dt',
    'hour_sin', 'hour_cos',
    'Bz_3h', 'VBs_6h', 'speed_3h',
    'Dst', 'Kp',
]
LOOKBACK = 24

# Model A — solar wind only (+6h/+12h/+24h)
FEATURE_COLS_A = [
    'Bz', 'Bt', 'By', 'speed', 'density', 'pressure',
    'Bz_neg', 'VBs', 'dp_dt',
    'hour_sin', 'hour_cos',
    'Bz_3h', 'VBs_6h', 'speed_3h',
]
HORIZONS_A = [6, 12, 24]
HORIZONS = [1, 3, 6]

# Live chart shows the last DISPLAY_HOURS of data. To backtest a forecast for
# the very first displayed hour, the model needs LOOKBACK hours of history
# before it *and* enough runway for the longest horizon — so fetch extra
# padding up front and trim back to DISPLAY_HOURS just for what's shown.
DISPLAY_HOURS = 48
TRACK_PAD_HOURS = LOOKBACK + max(HORIZONS)

NOAA_SOLAR_WIND = 'https://services.swpc.noaa.gov/products/geospace/propagated-solar-wind.json'
# NOAA's old mag-7-day.json / plasma-7-day.json (split IMF/plasma feeds, index-based
# columns) were retired without notice — this combined, named-column feed replaced
# them (~7 days of 1-min L1 solar wind data, both IMF and plasma in one file).
NOAA_DST    = 'https://services.swpc.noaa.gov/json/geospace/geospace_dst_7_day.json'
# Real-time estimated Kp (1-min cadence, 0-9 scale — matches model training scale)
NOAA_KP     = 'https://services.swpc.noaa.gov/json/planetary_k_index_1m.json'
# 3-hourly Kp, ~7 days of history — needed for CME preconditioning features
# (the 1-min feed above only covers a few recent hours)
NOAA_KP_3H  = 'https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json'

# ── CME multi-day outlook (LASCO catalog + trained arrival/severity model) ────
# CACTus is a fully automated real-time CME detector (~2-3h latency) — used
# live instead of CDAW's manually-reviewed "definitive" catalog (the one the
# model was trained on), which lags by months and is useless for a live feed.
CACTUS_LATEST_URL  = 'https://www.sidc.be/cactus/out/latestCMEs.html'
CME_AU_KM           = 1.496e8
CME_CANDIDATE_DAYS  = 5     # ignore CMEs older than this — outside the trained transit window
CME_PRECOND_HOURS   = 48    # matches training: Dst/Kp state in the 48h before the CME
CME_CLUSTER_HOURS   = 72    # matches training: count of other halo/partial-halo CMEs in the preceding 72h
CME_FLARE_WINDOW_BEFORE_H = 2   # matches training: flare search window around the CME's onset
CME_FLARE_WINDOW_AFTER_H  = 1
NOAA_XRAY_FLARES   = 'https://services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json'

# ── Main-phase model (storm main-phase onset detected -> predict intensity/duration) ──
# Onset = a FRESH downward crossing into storm: Dst drops to <= threshold having
# been quiet just before. This (unlike an earlier "+Dst jump" definition) does NOT
# fire on recovery-phase bounces, and correctly anchors on the true main-phase start.
NOAA_F107            = 'https://services.swpc.noaa.gov/json/f107_cm_flux.json'
MP_ONSET_DST_THRESHOLD = -30.0  # Dst crossing this (downward) marks a main-phase onset
MP_PRE_QUIET_MAX_DST   = -20.0  # must have peaked at least this quiet in the prior window
MP_PRE_QUIET_H         = 6      # look-back window for the "was it quiet before?" test
MP_ONSET_LOOKBACK_H  = 72       # how far back in the live window to look for a recent onset
MP_PRECOND_HOURS     = 48       # matches training: Dst/Kp state in the 48h before onset
MP_FIRST_H           = 3        # matches training: post-onset window for Bz-persistence features
MP_ARCHIVE_GRACE_H   = 6        # how long to keep showing "recovering" after resolution before the
                                 # banner drops it entirely and it's archive-only (see Archive tab)

# ── Historical storm definitions ──────────────────────────────────────────────
STORMS = OrderedDict([
    ('May 2024 — Carrington-class (Dst ≈ −412 nT)', {
        'start': '2024-05-08', 'end': '2024-05-14',
        'peak':  '2024-05-11',
        'description': 'Strongest storm in 20 years. Multiple X-class flares from AR3664. Aurora visible at tropical latitudes.',
    }),
    ('Halloween 2003 (Dst ≈ −353 nT)', {
        'start': '2003-10-27', 'end': '2003-11-02',
        'peak':  '2003-10-30',
        'description': 'Back-to-back X17 and X28 flares. Aurora observed as far south as Texas and Florida.',
    }),
    ("St. Patrick's Day 2015 (Dst ≈ −222 nT)", {
        'start': '2015-03-15', 'end': '2015-03-20',
        'peak':  '2015-03-17',
        'description': 'Fast CME produced a G4-level storm. Major HF radio disruption.',
    }),
    ('September 2017 (Dst ≈ −142 nT)', {
        'start': '2017-09-05', 'end': '2017-09-11',
        'peak':  '2017-09-08',
        'description': 'X9.3 flare — strongest in a decade — followed by a major CME impact.',
    }),
    ('June 2026 — G3 Storm', {
        'start': '2026-06-02', 'end': '2026-06-08',
        'peak':  '2026-06-04',
        'description': 'G3-level geomagnetic storm (June 2026). Data fetched live from NASA SPDF.',
    }),
    ('August 2018 — G3 Storm (Dst approx -174 nT)', {
        'start': '2018-08-24', 'end': '2018-08-28',
        'peak':  '2018-08-26',
        'description': 'G3-level storm driven by a coronal hole high-speed stream. Clean isolated event during solar minimum.',
    }),
    ('August 2011 — G3 Storm (Dst approx -113 nT)', {
        'start': '2011-08-04', 'end': '2011-08-08',
        'peak':  '2011-08-06',
        'description': 'G3 storm from an X6.9 flare. Part of an active August 2011 period with multiple CME impacts.',
    }),
    ('November 2017 — G3 Storm (Dst approx -123 nT)', {
        'start': '2017-11-06', 'end': '2017-11-10',
        'peak':  '2017-11-08',
        'description': 'G3-level storm following the active September 2017 period. Good contrast against the stronger Sep 2017 event.',
    }),
])

# OMNI2 column indices (0-based). See format doc:
# https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2.text
# NOTE: previously By/Bz/Kp/density pointed at the wrong columns (read Bx GSE/GSM,
# By GSE, AE-index, and flow-latitude-angle respectively) -- verified word-by-word
# against the NASA format doc and corrected here. Same bug already fixed in
# main_phase.ipynb; this was the last remaining place it lived (docs/MAIN_PHASE.md).
OMNI_COLS = {
    'year': 0, 'doy': 1, 'hour': 2,
    'Bt': 9, 'By': 15, 'Bz': 16,   # By/Bz GSM
    'speed': 24, 'density': 23, 'pressure': 28,
    'Dst': 40, 'Kp': 38,
}
OMNI_FILL = {
    'Bz': 999.9, 'Bt': 999.9, 'By': 999.9,
    'speed': 9999.0, 'density': 999.9, 'pressure': 99.99,
    'Dst': 99999.0, 'Kp': 99,
}

# ── Model ─────────────────────────────────────────────────────────────────────
class StormLSTM(nn.Module):
    def __init__(self, input_size, hidden=128, layers=2, dropout=0.2, n_outputs=3):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden, layers, batch_first=True, dropout=dropout)
        self.attn = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, n_outputs),
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        w   = torch.softmax(self.attn(out), dim=1)
        ctx = (w * out).sum(dim=1)
        return self.head(ctx)

# ── Helpers ───────────────────────────────────────────────────────────────────
def storm_label(dst: float):
    if dst > -30:
        return 'Quiet', '#4ade80'
    elif -50 < dst <= -30:
        return 'Weak', '#a3e635'
    elif -100 < dst <= -50:
        return 'Moderate', '#fbbf24'
    elif -200 < dst <= -100:
        return 'Intense', '#f87171'
    else:  # dst <= -200
        return 'Extreme', '#ef4444'

# Empirical Dst -> Kp lookup (Tier 1.6) — computed once from the full NASA OMNI2 hourly
# archive (1963-2026, 556,104 hourly Dst/Kp pairs), not a formula. Kp is a 3-hourly *global*
# index while Dst is *hourly* and reflects the equatorial ring current specifically, so the
# mapping is a real distribution, not a 1:1 function — reported as median + 10-90th percentile
# range rather than a single point value.
KP_BY_DST_BAND = [
    # (dst_upper_exclusive, dst_lower_inclusive, median_kp, p10_kp, p90_kp)
    (1e9,   -30,  1.7, 0.3, 3.3),
    (-30,   -50,  3.3, 1.7, 4.7),
    (-50,  -100,  4.3, 2.3, 6.0),
    (-100, -200,  6.0, 4.0, 7.7),
    (-200, -1e9,  8.0, 6.7, 8.7),
]

def expected_kp(dst: float):
    """Returns (median_kp, p10_kp, p90_kp) for the empirical Kp distribution observed
    at this Dst level, from OMNI2 1963-2026. Not a formula — Kp/Dst are different
    physical indices, so this is a statistical companion, not a conversion."""
    for hi, lo, med, p10, p90 in KP_BY_DST_BAND:
        if lo < dst <= hi:
            return med, p10, p90
    return KP_BY_DST_BAND[-1][2:]  # deepest band as fallback for anything more extreme

def storm_probability(pred_dst: float, rmse: float, threshold: float = STORM_THRESHOLD) -> float:
    """Probability (%) that the true Dst at this horizon is <= threshold.

    Treats the forecast error as Gaussian: mean = point prediction, sigma = the
    model's per-horizon RMSE (the same value already used for the +-1sigma
    confidence bands). P(Dst <= threshold) = Phi((threshold - pred) / sigma).
    """
    if rmse <= 0:
        return 100.0 if pred_dst <= threshold else 0.0
    z = (threshold - pred_dst) / (rmse * math.sqrt(2))
    return 100.0 * 0.5 * (1 + math.erf(z))

def fetch_json(url, retries=5, max_bytes=5 * 1024 * 1024):
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=20, stream=True)
            r.raise_for_status()
            chunks, total = [], 0
            for chunk in r.iter_content(chunk_size=65536):
                chunks.append(chunk)
                total += len(chunk)
                if total >= max_bytes:
                    break
            return json.loads(b''.join(chunks).decode('utf-8', errors='replace'))
        except json.JSONDecodeError:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f'JSON decode failed after {retries} attempts for {url}')
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
            else:
                raise RuntimeError(f'Failed to fetch {url}: {e}')

def parse_solar_wind(data):
    """Parses NOAA's combined propagated-solar-wind.json (replaces the old
    split mag-7-day.json / plasma-7-day.json feeds). Named columns, not
    index-based, so this doesn't rely on positional guesses like the old feed did."""
    header, rows = data[0], [r for r in data[1:] if r[0] is not None]
    df = pd.DataFrame(rows, columns=header)
    df['time'] = pd.to_datetime(df['time_tag'], utc=True)
    df = df.set_index('time')[['bz', 'bt', 'by', 'speed', 'density']].astype(float)
    df = df.rename(columns={'bz': 'Bz', 'bt': 'Bt', 'by': 'By'})
    df['Bz'] = df['Bz'].clip(-150, 150)
    df['Bt'] = df['Bt'].clip(0, 150)
    df['By'] = df['By'].clip(-150, 150)
    df['speed']    = df['speed'].clip(200, 2000)
    df['density']  = df['density'].clip(0, 200)
    df['pressure'] = (1.67e-6 * df['density'] * df['speed'] ** 2).clip(0, 100)
    return df.resample('1h').mean()

def parse_dst(data):
    df = pd.DataFrame(data)
    df['time'] = pd.to_datetime(df['time_tag'], utc=True)
    df = df.set_index('time')[['dst']].rename(columns={'dst': 'Dst'}).astype(float)
    df['Dst'] = df['Dst'].clip(-600, 100)
    return df.resample('1h').mean()

def parse_kp(data):
    """Parse NOAA 1-min estimated Kp.
    NOAA reports Kp on 0-9 scale — the same scale the model was trained on
    (notebook Cell 9 does df['Kp'] = df['Kp'].clip(0,90) / 10).
    """
    df = pd.DataFrame(data)
    df['time'] = pd.to_datetime(df['time_tag'], utc=True)
    df = df.set_index('time')[['estimated_kp']].rename(columns={'estimated_kp': 'Kp'}).astype(float)
    df['Kp'] = df['Kp'].clip(0, 9)
    return df.resample('1h').mean()

# ── CME multi-day outlook ───────────────────────────────────────────────────
def _cme_to_float(s):
    s = s.strip().rstrip('*')
    if s in ('', '----', '------', '-------', '------.', '--------'):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan

def parse_cactus_catalog(html_text: str) -> pd.DataFrame:
    """Parse CACTus's real-time CME list (latestCMEs.html).

    CACTus measures different quantities than the CDAW catalog the model was
    trained on (median/min/max velocity instead of linear/initial/final/20R
    fit speeds, no acceleration, a different halo-width convention) — this
    maps CACTus fields onto the CDAW-shaped feature set as a documented
    approximation:
      linear_speed  <- v (median velocity)
      speed_initial <- minv, speed_final <- maxv, speed_20r <- v
      accel         <- (maxv - minv) / dt0  (rough proxy, not a true fit)
      width, mpa    <- da, pa directly (same physical quantities)
      is_halo       <- da >= 270 (CACTus's own 'IV' halo tier)
      is_partial_halo <- 90 <= da < 270 ('II'/'III' tiers)
    """
    import re
    stripped = re.sub(r'<[^>]+>', '', html_text)
    records = []
    for line in stripped.splitlines():
        m = re.match(
            r'^\s*\d+\|(\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2})\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|'
            r'\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|',
            line,
        )
        if not m:
            continue
        t0_s, dt0_s, pa_s, da_s, v_s, dv_s, minv_s, maxv_s = m.groups()
        try:
            dt = pd.Timestamp(t0_s.replace('/', '-'), tz='UTC')
        except Exception:
            continue
        dt0, da, v, minv, maxv = float(dt0_s), float(da_s), float(v_s), float(minv_s), float(maxv_s)
        records.append({
            'time': dt,
            'is_halo': da >= 270,
            'is_partial_halo': 90 <= da < 270,
            'width': da,
            'linear_speed': v,
            'speed_initial': minv,
            'speed_final': maxv,
            'speed_20r': v,
            'accel': (maxv - minv) / dt0 if dt0 > 0 else 0.0,
            'mpa': float(pa_s),
        })
    return pd.DataFrame(records).set_index('time').sort_index()

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_cme_catalog() -> pd.DataFrame:
    r = requests.get(CACTUS_LATEST_URL, timeout=30)
    r.raise_for_status()
    return parse_cactus_catalog(r.text)

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_cme_precond_data():
    """Longer-history Dst + Kp, just for CME preconditioning features
    (independent of the live dashboard's own 48h display window)."""
    raw_dst = fetch_json(NOAA_DST)
    raw_kp = fetch_json(NOAA_KP_3H)
    dst = parse_dst(raw_dst)['Dst']
    kp_df = pd.DataFrame(raw_kp)
    kp_df['time'] = pd.to_datetime(kp_df['time_tag'], utc=True)
    kp = kp_df.set_index('time')['Kp'].astype(float).sort_index()
    return dst, kp

@st.cache_data(ttl=1800, show_spinner=False)
def fetch_goes_flares() -> pd.Series:
    """Recent GOES X-ray flare peak flux (W/m^2), indexed by peak time.
    Only used when the X-ray flare feature is enabled — a small, real but
    modest improvement to severity estimates (see docs/CME_OUTLOOK.md)."""
    raw = fetch_json(NOAA_XRAY_FLARES)
    df = pd.DataFrame(raw)
    df['time'] = pd.to_datetime(df['max_time'], utc=True)
    return df.set_index('time')['max_xrlong'].astype(float).sort_index()

@st.cache_resource(show_spinner=False)
def load_cme_model(use_xray: bool = False):
    filename = 'cme_model_xray.pkl' if use_xray else 'cme_model.pkl'
    with open(DATA / filename, 'rb') as f:
        return pickle.load(f)

def _score_cme_candidates(now_ts: pd.Timestamp, use_xray: bool = False):
    """Scores every halo/partial-halo CME from the last CME_CANDIDATE_DAYS
    (not just the single best one) — shared by compute_cme_outlook (banner,
    picks the top candidate) and compute_cme_watchlist (full list + archiving).
    Each result includes 'window_end' (arrival_time + arrival_mae_h) so callers
    can split pending vs. already-passed themselves."""
    cme = fetch_cme_catalog()
    dst, kp = fetch_cme_precond_data()
    model = load_cme_model(use_xray)
    flares = fetch_goes_flares() if use_xray else None

    candidate_cutoff = now_ts - pd.Timedelta(days=CME_CANDIDATE_DAYS)
    candidates = cme[(cme.index >= candidate_cutoff) & (cme.index <= now_ts) &
                      (cme['is_halo'] | cme['is_partial_halo'])].copy()
    if len(candidates) == 0:
        return []

    dst_times, dst_vals = dst.index, dst.values
    kp_times, kp_vals = kp.index, kp.values
    all_event_times = cme.index.values.astype('datetime64[ns]')

    rows = []
    for t0, row in candidates.iterrows():
        speed = row['linear_speed']
        if pd.isna(speed) or speed <= 0:
            continue
        transit_estimate_h = (CME_AU_KM / speed) / 3600

        lo = dst_times.searchsorted(t0 - pd.Timedelta(hours=CME_PRECOND_HOURS))
        hi = dst_times.searchsorted(t0)
        precond_dst_mean = np.nanmean(dst_vals[lo:hi]) if hi > lo else np.nan
        precond_dst_min = np.nanmin(dst_vals[lo:hi]) if hi > lo else np.nan
        klo = kp_times.searchsorted(t0 - pd.Timedelta(hours=CME_PRECOND_HOURS))
        khi = kp_times.searchsorted(t0)
        precond_kp_mean = np.nanmean(kp_vals[klo:khi]) if khi > klo else np.nan

        t0_np = np.datetime64(t0.tz_convert('UTC').tz_localize(None))
        clo = np.searchsorted(all_event_times, t0_np - np.timedelta64(CME_CLUSTER_HOURS, 'h'))
        chi = np.searchsorted(all_event_times, t0_np)
        cluster_count_72h = chi - clo
        hours_since_prior = ((t0_np - all_event_times[chi - 1]) / np.timedelta64(1, 'h')) if chi > 0 else 9999.0

        if flares is not None:
            flo = flares.index.searchsorted(t0 - pd.Timedelta(hours=CME_FLARE_WINDOW_BEFORE_H))
            fhi = flares.index.searchsorted(t0 + pd.Timedelta(hours=CME_FLARE_WINDOW_AFTER_H))
            flare_flux = float(flares.values[flo:fhi].max()) if fhi > flo else 0.0
            flare_data_available = 1.0
        else:
            flare_flux, flare_data_available = 0.0, 0.0

        feat = {
            'linear_speed': speed, 'speed_initial': row['speed_initial'],
            'speed_final': row['speed_final'], 'speed_20r': row['speed_20r'],
            'accel': row['accel'], 'width': row['width'], 'mpa': row['mpa'],
            'transit_estimate_h': transit_estimate_h,
            'is_halo': float(row['is_halo']), 'is_partial_halo': float(row['is_partial_halo']),
            'precond_dst_mean': precond_dst_mean, 'precond_dst_min': precond_dst_min,
            'precond_kp_mean': precond_kp_mean,
            'cluster_count_72h': cluster_count_72h,
            'hours_since_prior_halo': min(hours_since_prior, 9999.0),
            'flare_flux': flare_flux, 'flare_data_available': flare_data_available,
        }
        rows.append((t0, feat))

    if not rows:
        return []

    X = pd.DataFrame([f for _, f in rows], columns=model['features'])
    if X.isna().any(axis=None):
        X = X.fillna(X.mean(numeric_only=True))

    proba = model['classifier'].predict_proba(X)[:, 1]
    arrival_h = model['reg_arrival'].predict(X)
    severity = model['reg_severity'].predict(X)

    results = []
    for (t0, _), p, ah, sv in zip(rows, proba, arrival_h, severity):
        arrival_time = t0 + pd.Timedelta(hours=float(ah))
        mae_h = model['metrics']['arrival_mae_h']
        window_end = arrival_time + pd.Timedelta(hours=mae_h)
        results.append({
            'cme_time': t0, 'probability': float(p), 'arrival_time': arrival_time,
            'arrival_mae_h': mae_h, 'severity_dst': float(sv), 'window_end': window_end,
        })
    return results

def compute_cme_outlook(now_ts: pd.Timestamp, use_xray: bool = False):
    """Returns the single most relevant pending CME outlook (dict) or None —
    used by the Storm Alert Banner. "Pending" = predicted arrival window
    hasn't fully passed yet. use_xray toggles between two trained models: the
    base one (kinematics + preconditioning + clustering) and one that also
    uses GOES X-ray flare association — see docs/CME_OUTLOOK.md."""
    pending = [r for r in _score_cme_candidates(now_ts, use_xray) if r['window_end'] >= now_ts]
    if not pending:
        return None
    return max(pending, key=lambda r: r['probability'])

def compute_cme_watchlist(now_ts: pd.Timestamp, use_xray: bool = False):
    """Returns (pending, newly_expired) — ALL scored halo/partial-halo CME
    candidates from the last CME_CANDIDATE_DAYS, split by whether their
    predicted arrival window has passed. Used by the CME Watch tab (shows
    `pending`, sorted soonest-arrival-first) and by archive_resolved_events
    (archives `expired` once, then they drop off future watchlists since
    they age out of the CME_CANDIDATE_DAYS catalog window)."""
    all_scored = _score_cme_candidates(now_ts, use_xray)
    pending = sorted((r for r in all_scored if r['window_end'] >= now_ts), key=lambda r: r['arrival_time'])
    expired = [r for r in all_scored if r['window_end'] < now_ts]
    return pending, expired

RECORDS_DIR = Path('records')
ARCHIVE_PATH = DATA / 'archive.json'

def load_archive() -> dict:
    if ARCHIVE_PATH.exists():
        return json.loads(ARCHIVE_PATH.read_text())
    return {'storms': [], 'cmes': []}

def archive_resolved_events(mp, expired_cmes):
    """Best-effort, idempotent (keyed by onset_time / cme_time): archives a
    storm once its main phase has resolved from observed data (peaked and
    recovering), and archives CME candidates once their predicted arrival
    window has passed — so the live banner/watchlist can drop them while a
    browsable record remains in the Archive tab."""
    archive = load_archive()
    existing_storms = {s['onset_time'] for s in archive['storms']}
    existing_cmes = {c['cme_time'] for c in archive['cmes']}
    changed = False

    if mp and mp['resolved_from_data']:
        key = mp['onset_time'].isoformat()
        if key not in existing_storms:
            archive['storms'].append({
                'onset_time': key,
                'onset_dst': mp['onset_dst'],
                'onset_drop_rate': mp['onset_drop_rate'],
                'group': mp['group'],
                'intensity_dst': mp['intensity_dst'],
                'peak_time': mp['peak_time'].isoformat(),
                'duration_h': mp['duration_h'],
                'predicted_intensity_dst': mp['predicted_intensity_dst'],
                'predicted_peak_time': mp['predicted_peak_time'].isoformat(),
                'recovery_time': mp['recovery']['recovery_time'].isoformat() if mp.get('recovery') else None,
                'archived_at': datetime.now(timezone.utc).isoformat(),
            })
            changed = True

    for c in expired_cmes:
        key = c['cme_time'].isoformat()
        if key not in existing_cmes:
            archive['cmes'].append({
                'cme_time': key,
                'probability': c['probability'],
                'arrival_time': c['arrival_time'].isoformat(),
                'arrival_mae_h': c['arrival_mae_h'],
                'severity_dst': c['severity_dst'],
                'archived_at': datetime.now(timezone.utc).isoformat(),
            })
            changed = True

    if changed:
        ARCHIVE_PATH.parent.mkdir(exist_ok=True)
        ARCHIVE_PATH.write_text(json.dumps(archive, indent=2))

def _serialize_outlook(outlook):
    if not outlook:
        return None
    return {
        'cme_time': outlook['cme_time'].isoformat(),
        'probability': outlook['probability'],
        'arrival_time': outlook['arrival_time'].isoformat(),
        'arrival_mae_h': outlook['arrival_mae_h'],
        'severity_dst': outlook['severity_dst'],
    }

def _serialize_main_phase(mp):
    if not mp:
        return None
    return {
        'onset_time': mp['onset_time'].isoformat(),
        'onset_dst': mp['onset_dst'],
        'onset_drop_rate': mp['onset_drop_rate'],
        'p_strong': mp['p_strong'],
        'group': mp['group'],
        'intensity_dst': mp['intensity_dst'],
        'duration_h': mp['duration_h'],
        'peak_time': mp['peak_time'].isoformat(),
        'hours_since_onset': mp['hours_since_onset'],
        'peak_passed': mp['peak_passed'],
        'resolved_from_data': mp['resolved_from_data'],
        'predicted_intensity_dst': mp['predicted_intensity_dst'],
        'predicted_peak_time': mp['predicted_peak_time'].isoformat(),
    }

def append_record_entry(now_ts: pd.Timestamp, df: pd.DataFrame):
    """Appends a timestamped entry to records/{YYYY-MM-DD}.json — one growing
    log per day (not overwritten). Only writes an entry when there's actually
    something to record: a pending CME outlook, or an active main-phase storm.
    Quiet reruns with nothing happening are skipped entirely, so the records
    folder doesn't fill up with "nothing happening" noise — once a CME or a
    storm's main phase IS active, every rerun logs it (both CME model variants
    side by side, and the main-phase prediction as it tracks toward its peak),
    so predictions can be compared against each other now and against what
    actually happened later."""
    outlook_base = compute_cme_outlook(now_ts, use_xray=False)
    outlook_xray = compute_cme_outlook(now_ts, use_xray=True)
    try:
        main_phase = compute_main_phase_outlook(df)
    except Exception:
        main_phase = None

    if outlook_base is None and outlook_xray is None and main_phase is None:
        return  # nothing occurring right now — skip logging

    flares_serialized = []
    if outlook_base is not None or outlook_xray is not None:
        flares_serialized = [{'time': t.isoformat(), 'flux': float(v)} for t, v in fetch_goes_flares().items()]

    RECORDS_DIR.mkdir(exist_ok=True)
    today = now_ts.strftime('%Y-%m-%d')
    path = RECORDS_DIR / f'{today}.json'

    entry = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'base': _serialize_outlook(outlook_base),
        'xray': _serialize_outlook(outlook_xray),
        'xray_flares': flares_serialized,
        'main_phase': _serialize_main_phase(main_phase),
    }

    if path.exists():
        day_log = json.loads(path.read_text())
    else:
        day_log = {'date': today, 'entries': []}
    day_log['entries'].append(entry)
    path.write_text(json.dumps(day_log, indent=2))

# ── Main-phase model ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_recovery_model():
    with open(DATA / 'recovery_model.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_resource(show_spinner=False)
def load_main_phase_model():
    with open(DATA / 'main_phase_model.pkl', 'rb') as f:
        return pickle.load(f)

@st.cache_data(ttl=3600, show_spinner=False)
def fetch_f107_now() -> float:
    """Latest 10.7cm solar radio flux (sfu). Slow-changing, so a 1h cache and
    single latest value is plenty for the main-phase feature."""
    raw = fetch_json(NOAA_F107)
    return float(raw[0]['flux'])

def compute_main_phase_outlook(df: pd.DataFrame):
    """If a storm main-phase onset happened recently in the live window, predict
    what the main phase will do: severity group, intensity (Dst minimum), and
    duration (hours to that minimum). Returns a dict or None.

    Onset = a FRESH downward crossing into storm — Dst drops to <= threshold
    having been quiet just before. This deliberately does NOT fire on
    recovery-phase bounces (where Dst climbs back up mid-storm), which an
    earlier "+Dst jump" definition wrongly treated as new onsets.

    df is the engineered live frame from fetch_live_data (hourly, has dDst_dt,
    dp_dt, Bz, By, speed, density, Dst, Kp). AE has no clean live feed and f10.7
    is fetched separately; any feature without a live value falls back to the
    model's stored training median."""
    model = load_main_phase_model()
    now_ts = df.index[-1]

    recent = df[df.index >= now_ts - pd.Timedelta(hours=MP_ONSET_LOOKBACK_H)]
    rv, rt = recent['Dst'].values, recent.index
    onset_time = None
    for i in range(MP_PRE_QUIET_H, len(rv)):
        if np.isnan(rv[i]) or np.isnan(rv[i - 1]):
            continue
        crossed_in = rv[i] <= MP_ONSET_DST_THRESHOLD and rv[i - 1] > MP_ONSET_DST_THRESHOLD
        was_quiet = np.nanmax(rv[i - MP_PRE_QUIET_H:i]) >= MP_PRE_QUIET_MAX_DST
        if crossed_in and was_quiet:
            onset_time = rt[i]      # keep scanning -> ends on the most recent onset
    if onset_time is None:
        return None
    onset = df.loc[onset_time]

    pre = df[(df.index >= onset_time - pd.Timedelta(hours=MP_PRECOND_HOURS)) & (df.index < onset_time)]
    med = model['feature_medians']
    try:
        f107 = fetch_f107_now()
    except Exception:
        f107 = med['onset_f107']

    # Post-onset Bz-persistence window (t0+1h, t0+1h+MP_FIRST_H] -- only available once
    # that much time has actually passed since onset; falls back to the training median
    # for a storm that just started (same reasoning as the AE fallback below).
    fh = df[(df.index >= onset_time + pd.Timedelta(hours=1)) & (df.index < onset_time + pd.Timedelta(hours=1 + MP_FIRST_H))]
    if len(fh):
        ey_south = (-fh['speed'] * fh['Bz'].clip(upper=0) / 1000)
        fh_mean_ey, fh_integrated_ey, fh_min_bz = float(ey_south.mean()), float(ey_south.sum()), float(fh['Bz'].min())
    else:
        fh_mean_ey, fh_integrated_ey, fh_min_bz = med['fh_mean_ey'], med['fh_integrated_ey'], med['fh_min_bz']

    onset_clock_rad = np.arctan2(onset['By'], onset['Bz'])
    onset_newell = (max(onset['speed'], 0) ** (4/3)) * (max(onset['Bt'], 0) ** (2/3)) * (abs(np.sin(onset_clock_rad / 2)) ** (8/3))

    feat = {
        'onset_dst': float(onset['Dst']),
        'onset_drop_rate': float(onset['dDst_dt']),
        'onset_pressure_jump': float(onset['dp_dt']),
        'onset_speed': float(onset['speed']),
        'onset_bz': float(onset['Bz']),
        'onset_by': float(onset['By']),
        'onset_density': float(onset['density']),
        'onset_ae': med['onset_ae'],   # no clean live AE feed -> stored training median
        'onset_f107': f107,
        'onset_kp': float(onset['Kp']),
        'onset_bt': float(onset['Bt']),
        'onset_newell': float(onset_newell),
        'precond_dst_mean': float(pre['Dst'].mean()) if len(pre) else med['precond_dst_mean'],
        'precond_dst_min': float(pre['Dst'].min()) if len(pre) else med['precond_dst_min'],
        'precond_kp_mean': float(pre['Kp'].mean()) if len(pre) else med['precond_kp_mean'],
        'precond_ae_max': med['precond_ae_max'],  # no clean live AE feed -> stored training median
        'fh_mean_ey': fh_mean_ey, 'fh_integrated_ey': fh_integrated_ey, 'fh_min_bz': fh_min_bz,
    }
    X = pd.DataFrame([{c: feat.get(c, med[c]) for c in model['features']}], columns=model['features'])
    X = X.fillna(pd.Series(med))

    # 3-way severity classifier: minor_moderate (G1/G2), strong (G3), severe_extreme (G4/G5)
    proba = model['classifier'].predict_proba(X)[0]
    classes = list(model['classifier'].classes_)
    group = classes[int(np.argmax(proba))]
    p_strong = float(1.0 - proba[classes.index('minor_moderate')])  # P(at least G3) — kept for the banner/records
    reg = model['regressors'][group]
    predicted_duration_h = float(reg['duration'].predict(X)[0])

    # The model's raw onset-time prediction — what it called from pre-storm /
    # onset-moment data alone. Kept UNMODIFIED so it can be shown and logged
    # against the actual outcome (this is the "what we calculated beforehand").
    model_intensity = float(reg['intensity'].predict(X)[0])
    predicted_peak_time = onset_time + pd.Timedelta(hours=predicted_duration_h)
    hours_since_onset = (now_ts - onset_time).total_seconds() / 3600

    # Guardrail for the LIVE best-estimate only: the storm is already at least as
    # deep as the lowest Dst observed since onset, so the figure we display while
    # it's still ongoing can never be shallower than that. The raw prediction
    # above is deliberately left out of this clamp.
    observed = df.loc[(df.index >= onset_time) & (df.index <= now_ts), 'Dst']
    observed_min = float(observed.min())
    observed_min_time = observed.idxmin()
    best_estimate_intensity = min(model_intensity, observed_min)

    # If the real observed Dst has already bottomed out and started recovering,
    # trust that over the one-shot forecast rather than keep asserting a future
    # peak the live data already contradicts.
    RECOVERY_MARGIN_NT = 10.0   # how far Dst must climb off its low to count as "recovering"
    RECOVERY_MIN_AGE_H = 2      # the low must be at least this old, so a blip isn't mistaken for a peak
    current_dst = float(df['Dst'].iloc[-1])
    min_age_h = (now_ts - observed_min_time).total_seconds() / 3600
    already_recovering = (current_dst >= observed_min + RECOVERY_MARGIN_NT) and (min_age_h >= RECOVERY_MIN_AGE_H)

    if already_recovering:
        intensity, peak_time, duration_h = observed_min, observed_min_time, (observed_min_time - onset_time).total_seconds() / 3600
    else:
        intensity, peak_time, duration_h = best_estimate_intensity, predicted_peak_time, predicted_duration_h

    # Recovery estimate — only meaningful once the storm has actually peaked (observed,
    # not predicted). Uses a separate model (data/recovery_model.pkl, Tier 1.5) trained
    # on peak-time state: how long from peak until Dst climbs back to quiet (>= -20 nT).
    recovery_eta = None
    if already_recovering:
        try:
            rmodel = load_recovery_model()
            rmed = rmodel['feature_medians']
            rpost = df[(df.index >= peak_time + pd.Timedelta(hours=1)) & (df.index < peak_time + pd.Timedelta(hours=4))]
            rfeat = {
                'peak_dst': intensity,
                'duration_to_peak_h': duration_h,
                'onset_kp': feat['onset_kp'],
                'onset_f107': feat['onset_f107'],
                'onset_ae': feat['onset_ae'],
                'post_peak_bz_mean': float(rpost['Bz'].mean()) if len(rpost) else rmed['post_peak_bz_mean'],
                'post_peak_speed_mean': float(rpost['speed'].mean()) if len(rpost) else rmed['post_peak_speed_mean'],
                'severity_code': {'minor_moderate': 0, 'strong': 1, 'severe_extreme': 2}[group],
            }
            rX = pd.DataFrame([{c: rfeat.get(c, rmed[c]) for c in rmodel['features']}], columns=rmodel['features'])
            recovery_h = float(rmodel['regressor'].predict(rX)[0])
            recovery_eta = {
                'recovery_h': recovery_h,
                'recovery_time': peak_time + pd.Timedelta(hours=recovery_h),
                'recovery_mae_h': rmodel['metrics']['recovery_mae_h'],
            }
        except Exception:
            recovery_eta = None  # best-effort -- never break the banner over this

    return {
        'onset_time': onset_time,
        'onset_dst': feat['onset_dst'],
        'onset_drop_rate': feat['onset_drop_rate'],
        'p_strong': p_strong,
        'group': group,
        'intensity_dst': intensity,
        'duration_h': duration_h,
        'peak_time': peak_time,
        'hours_since_onset': hours_since_onset,
        'peak_passed': already_recovering or now_ts >= predicted_peak_time,
        'resolved_from_data': already_recovering,
        'predicted_intensity_dst': model_intensity,
        'predicted_peak_time': predicted_peak_time,
        'intensity_mae': model['metrics']['intensity_mae_nt'],
        'duration_mae': model['metrics']['duration_mae_h'],
        'recovery': recovery_eta,
    }

def engineer_features(df):
    d = df.copy()
    d['Bz_neg']   = d['Bz'].clip(upper=0).abs()
    d['VBs']      = d['speed'] * d['Bz_neg'] / 1000
    d['dp_dt']    = d['pressure'].diff().fillna(0)
    d['dDst_dt']  = d['Dst'].diff().fillna(0)
    d['hour_sin'] = np.sin(2 * np.pi * d.index.hour / 24)
    d['hour_cos'] = np.cos(2 * np.pi * d.index.hour / 24)
    d['Bz_3h']    = d['Bz'].rolling(3).mean().fillna(d['Bz'])
    d['VBs_6h']   = d['VBs'].rolling(6).mean().fillna(d['VBs'])
    d['speed_3h'] = d['speed'].rolling(3).mean().fillna(d['speed'])
    return d.dropna()

# ── Stratified ensemble (three LSTMs, one per storm regime) ───────────────────
class StratifiedEnsemble:
    REGIMES = ['quiet', 'moderate', 'intense']

    def __init__(self, input_size: int, device: str = 'cpu'):
        self.device = device
        self.models = {
            r: StormLSTM(input_size).to(device) for r in self.REGIMES
        }

    def get_regime(self, dst_val: float) -> str:
        if dst_val <= MODERATE_THRESHOLD:
            return 'intense'
        if dst_val <= QUIET_THRESHOLD:
            return 'moderate'
        return 'quiet'

    def predict(self, x_tensor: torch.Tensor, current_dst: float) -> torch.Tensor:
        regime = self.get_regime(current_dst)
        self.models[regime].eval()
        with torch.no_grad():
            return self.models[regime](x_tensor)

    def eval(self):
        for m in self.models.values():
            m.eval()
        return self

    def load_state_dicts(self, states: dict):
        for regime, sd in states.items():
            self.models[regime].load_state_dict(sd)


# ── Transformer ───────────────────────────────────────────────────────────────
class TransformerModel(nn.Module):
    def __init__(self, input_size, d_model=64, nhead=4, num_layers=2,
                 dropout=0.2, n_outputs=3):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        enc = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward=256, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, n_outputs),
        )
    def forward(self, x):
        return self.head(self.encoder(self.input_proj(x))[:, -1, :])


# ── TCN ───────────────────────────────────────────────────────────────────────
class Chomp1d(nn.Module):
    def __init__(self, s): super().__init__(); self.s = s
    def forward(self, x): return x[:, :, :-self.s].contiguous()

class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, ks, dil, drop):
        super().__init__()
        pad = (ks - 1) * dil
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, ks, dilation=dil, padding=pad), Chomp1d(pad),
            nn.ReLU(), nn.Dropout(drop),
            nn.Conv1d(out_ch, out_ch, ks, dilation=dil, padding=pad), Chomp1d(pad),
            nn.ReLU(), nn.Dropout(drop),
        )
        self.skip = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU()
    def forward(self, x): return self.relu(self.net(x) + self.skip(x))

class TCNModel(nn.Module):
    def __init__(self, input_size, channels=None, ks=3, dropout=0.2, n_outputs=3):
        super().__init__()
        if channels is None:
            channels = [64, 128, 128]
        blocks, inc = [], input_size
        for i, outc in enumerate(channels):
            blocks.append(TCNBlock(inc, outc, ks, 2**i, dropout))
            inc = outc
        self.net  = nn.Sequential(*blocks)
        self.head = nn.Sequential(
            nn.Linear(channels[-1], 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, n_outputs),
        )
    def forward(self, x): return self.head(self.net(x.permute(0, 2, 1))[:, :, -1])


# ── Weighted ensemble (LSTM + Transformer + TCN with per-horizon meta-weights) ─
class WeightedEnsemble:
    MODEL_CLS = {'LSTM': StormLSTM, 'Transformer': TransformerModel, 'TCN': TCNModel}

    def __init__(self, input_size, device='cpu'):
        self.device = device
        self.models = {
            name: cls(input_size).to(device)
            for name, cls in self.MODEL_CLS.items()
        }
        self.meta_weights = None
        self.model_names  = list(self.MODEL_CLS.keys())

    def load_checkpoint(self, ckpt):
        for name, sd in ckpt['model_states'].items():
            self.models[name].load_state_dict(sd)
        self.meta_weights = ckpt['meta_weights']
        self.model_names  = ckpt['model_names']

    def eval(self):
        for m in self.models.values(): m.eval()
        return self

    def predict(self, x_tensor):
        preds = []
        with torch.no_grad():
            for name in self.model_names:
                out = self.models[name](x_tensor).cpu().numpy()
                preds.append(out[0])
        preds = np.stack(preds, axis=1)   # (n_horizons, n_models)
        return np.array([float(preds[j] @ self.meta_weights[j]) for j in range(preds.shape[0])])


# ── Stratified + Weighted ensemble (regime-routed, LSTM+Transformer+TCN per regime) ──
class StratifiedWeightedEnsemble:
    REGIMES    = ['quiet', 'moderate', 'intense']
    ARCH_CLS   = {'LSTM': StormLSTM, 'Transformer': TransformerModel, 'TCN': TCNModel}

    def __init__(self, input_size, device='cpu'):
        self.device = device
        self.models = {r: {a: cls(input_size).to(device) for a, cls in self.ARCH_CLS.items()}
                        for r in self.REGIMES}
        self.arch_names = list(self.ARCH_CLS.keys())
        self.weights = {r: np.ones((len(HORIZONS), len(self.arch_names))) / len(self.arch_names)
                        for r in self.REGIMES}

    def get_regime(self, dst_val: float) -> str:
        if dst_val <= MODERATE_THRESHOLD:
            return 'intense'
        if dst_val <= QUIET_THRESHOLD:
            return 'moderate'
        return 'quiet'

    def load_checkpoint(self, ckpt):
        for regime, archs in ckpt['model_states'].items():
            for arch, sd in archs.items():
                self.models[regime][arch].load_state_dict(sd)
        self.weights = ckpt['weights']
        self.arch_names = ckpt['arch_names']

    def eval(self):
        for regime_models in self.models.values():
            for m in regime_models.values():
                m.eval()
        return self

    def predict(self, x_tensor, current_dst: float):
        """Returns SCALED-space prediction (matches scaler_y's target space)."""
        regime = self.get_regime(current_dst)
        preds = []
        with torch.no_grad():
            for a in self.arch_names:
                preds.append(self.models[regime][a](x_tensor).cpu().numpy()[0])
        preds = np.stack(preds, axis=1)          # (horizons, archs)
        w = self.weights[regime]                  # (horizons, archs)
        return np.array([float(preds[j] @ w[j]) for j in range(preds.shape[0])])


# ── Model A ensemble (solar wind routing) ─────────────────────────────────────
class EarlyWarnEnsemble:
    REGIMES = ['quiet', 'moderate', 'intense']

    def __init__(self, input_size, device='cpu'):
        self.device = device
        self.models = {r: StormLSTM(input_size).to(device) for r in self.REGIMES}

    def get_regime(self, vbs_6h, bz_3h):
        if vbs_6h >= VBS_INTENSE  or bz_3h <= BZ_INTENSE:  return 'intense'
        if vbs_6h >= VBS_MODERATE or bz_3h <= BZ_MODERATE: return 'moderate'
        return 'quiet'

    def predict(self, x_tensor, vbs_6h, bz_3h):
        m = self.models[self.get_regime(vbs_6h, bz_3h)]
        m.eval()
        with torch.no_grad():
            return m(x_tensor)

    def eval(self):
        for m in self.models.values(): m.eval()
        return self

    def load_state_dicts(self, states):
        for r, sd in states.items(): self.models[r].load_state_dict(sd)


# ── Cached loaders ────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    checkpoint = torch.load(DATA / 'storm_model.pt', map_location=DEVICE, weights_only=False)
    model = StormLSTM(input_size=len(FEATURE_COLS), n_outputs=len(HORIZONS)).to(DEVICE)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()
    # Use checkpoint-stored accuracy if available (written by ensemble_model.ipynb
    # on the same test set), otherwise fall back to hardcoded values.
    stored_acc = checkpoint.get('accuracy', {})
    acc = {}
    for h_key, defaults in ACCURACY.items():
        stored = stored_acc.get(h_key, {})
        # checkpoint stores R2 key (no ²) — normalise
        if 'R2' in stored and 'R²' not in stored:
            stored['R²'] = stored.pop('R2')
        acc[h_key] = {**defaults, **stored}
    return model, checkpoint['scaler_X'], checkpoint['scaler_y'], acc


@st.cache_resource
def load_ensemble_model():
    ckpt = torch.load(DATA / 'ensemble_model.pt', map_location=DEVICE, weights_only=False)
    ensemble = StratifiedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
    ensemble.load_state_dicts(ckpt['model_states'])
    ensemble.eval()
    return ensemble, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})

@st.cache_resource
def load_weighted_ensemble():
    ckpt = torch.load(DATA / 'weighted_ensemble.pt', map_location=DEVICE, weights_only=False)
    we   = WeightedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
    we.load_checkpoint(ckpt)
    we.eval()
    return we, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})

@st.cache_resource
def load_stratified_weighted_ensemble():
    ckpt = torch.load(DATA / 'stratified_weighted_ensemble.pt', map_location=DEVICE, weights_only=False)
    swe  = StratifiedWeightedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
    swe.load_checkpoint(ckpt)
    swe.eval()
    return swe, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})

@st.cache_resource
def load_model_a():
    ckpt = torch.load(DATA / 'model_a.pt', map_location=DEVICE, weights_only=False)
    ew   = EarlyWarnEnsemble(input_size=len(FEATURE_COLS_A), device=DEVICE)
    ew.load_state_dicts(ckpt['model_states'])
    ew.eval()
    return ew, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})


def run_model_a_prediction(ew, scaler_X_a, scaler_y_a, df):
    window = df[FEATURE_COLS_A].iloc[-LOOKBACK:].values
    X      = scaler_X_a.transform(window)
    X_t    = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
    vbs_6h = float(df['VBs_6h'].iloc[-1])
    bz_3h  = float(df['Bz_3h'].iloc[-1])
    pred_s = ew.predict(X_t, vbs_6h, bz_3h).cpu().numpy()
    return scaler_y_a.inverse_transform(pred_s)[0]  # [+6h, +12h, +24h]


@st.cache_data(ttl=300)
def fetch_live_data():
    """Fetch and join live NOAA feeds.

    Returns (df, meta). `df` is the model-ready frame: hourly, forward-filled
    (short gaps only) and trimmed to rows where every feature is present — this
    is what LOOKBACK slicing and the model actually consume.

    `meta` carries the *true* freshest timestamp/value seen on each raw feed,
    straight off the wire before any resampling or gap-filling. Dst and Kp
    update independently of the solar-wind (mag/plasma) feed, and the latter
    can silently stall for hours (a real, fairly common NOAA/DSCOVR outage) —
    when that happens `df`'s last row lags behind what's actually current, and
    meta is how the UI surfaces that instead of silently showing stale data
    with no explanation.
    """
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_sw     = ex.submit(fetch_json, NOAA_SOLAR_WIND)
        f_dst    = ex.submit(fetch_json, NOAA_DST)
        f_kp     = ex.submit(fetch_json, NOAA_KP)
        raw_sw, raw_dst = f_sw.result(), f_dst.result()
        # Kp is best-effort — fall back to 0 if the endpoint fails
        try:
            raw_kp = f_kp.result()
            df_kp  = parse_kp(raw_kp)
        except Exception:
            raw_kp = None
            df_kp  = None

    df_sw     = parse_solar_wind(raw_sw)
    df_dst    = parse_dst(raw_dst)

    # True last-updated timestamps, read straight off the raw (pre-resample) feeds.
    # Bz/By/Bt and speed/density now come from the same combined feed, so
    # last_mag_time/last_plasma_time are identical — kept as two keys since the
    # staleness banner below reads both (min of the two), harmless either way.
    last_sw_time = pd.to_datetime(raw_sw[-1][0], utc=True)
    meta = {
        'last_dst_time':    pd.to_datetime(raw_dst[-1]['time_tag'], utc=True),
        'last_dst_value':   float(raw_dst[-1]['dst']),
        'last_mag_time':    last_sw_time,
        'last_plasma_time': last_sw_time,
        'last_kp_time':     pd.to_datetime(raw_kp[-1]['time_tag'], utc=True) if raw_kp else None,
        'fetched_at':       pd.Timestamp.now(tz='UTC'),
    }

    cutoff = df_dst.index[-1] - pd.Timedelta(hours=DISPLAY_HOURS + TRACK_PAD_HOURS)
    df_dst = df_dst[df_dst.index >= cutoff]

    df = df_dst.join(df_sw, how='left')

    if df_kp is not None:
        df = df.join(df_kp, how='left')
        df['Kp'] = df['Kp'].ffill(limit=6).fillna(0.0).clip(0, 9)
    else:
        df['Kp'] = 0.0   # fallback: quiet-baseline (imperfect but safe)

    # If the solar-wind feed (Bz/speed/density/pressure) stalls, keep carrying
    # the last known reading forward indefinitely rather than freezing "now"
    # a few hours after the outage started — the staleness warning banner
    # (built from `meta` above) is what tells the user this is happening, so
    # it's safe to just keep going with the latest available reading here.
    df = df.ffill().dropna()
    return engineer_features(df), meta

def run_prediction(model, scaler_X, scaler_y, df):
    window = df[FEATURE_COLS].iloc[-LOOKBACK:].values
    X      = scaler_X.transform(window)
    X_t    = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pred_scaled = model(X_t).cpu().numpy()
    return scaler_y.inverse_transform(pred_scaled)[0]


def run_weighted_prediction(we, scaler_X, scaler_y, df):
    window = df[FEATURE_COLS].iloc[-LOOKBACK:].values
    X_t    = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
    return scaler_y.inverse_transform(we.predict(X_t).reshape(1, -1))[0]

def run_ensemble_prediction(ensemble, scaler_X, scaler_y, df):
    window      = df[FEATURE_COLS].iloc[-LOOKBACK:].values
    X           = scaler_X.transform(window)
    X_t         = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
    current_dst = float(df['Dst'].iloc[-1])
    pred_scaled = ensemble.predict(X_t, current_dst).cpu().numpy()
    return scaler_y.inverse_transform(pred_scaled)[0]

def run_stratified_weighted_prediction(swe, scaler_X, scaler_y, df):
    window      = df[FEATURE_COLS].iloc[-LOOKBACK:].values
    X_t         = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
    current_dst = float(df['Dst'].iloc[-1])
    pred_scaled = swe.predict(X_t, current_dst)
    return scaler_y.inverse_transform(pred_scaled.reshape(1, -1))[0]


def compute_forecast_track(df, predict_fn, lookback=LOOKBACK, horizons=HORIZONS):
    """Walk-forward backtest over the live window.

    For every past hour that has enough trailing history, re-runs the model
    using only data available as of that hour, so the chart can show what was
    actually forecast at each point next to what actually happened — not just
    the single forecast anchored on "now".
    """
    records, times = [], []
    for i in range(lookback - 1, len(df)):
        window = df[FEATURE_COLS].iloc[i - lookback + 1:i + 1].values
        if np.any(np.isnan(window)):
            continue
        current_dst = float(df['Dst'].iloc[i])
        pred = predict_fn(window, current_dst)
        times.append(df.index[i])
        records.append({f'pred_{h}h': float(pred[j]) for j, h in enumerate(horizons)})
    return pd.DataFrame(records, index=pd.DatetimeIndex(times, name='anchor_time'))

# ── Historical storm data loaders ─────────────────────────────────────────────

@st.cache_data(show_spinner='Fetching OMNI2 data from NASA SPDF...', ttl=3600)
def fetch_omni_year(year: int) -> pd.DataFrame:
    """Download a single-year OMNI2 flat file from NASA SPDF and return a parsed DataFrame.

    URL pattern: https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat
    Format is identical to the annual omni2_all_years.dat.txt file.
    Cached for 1 hour (ttl=3600) so re-runs within a session don't re-download.
    """
    from io import StringIO
    url = f'https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{year}.dat'
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
    except Exception as e:
        raise RuntimeError(f'Could not fetch OMNI2 {year} data from NASA SPDF: {e}')

    raw = pd.read_csv(StringIO(resp.text), sep=r'\s+', header=None, dtype=np.float32)

    df = pd.DataFrame({
        'year':     raw.iloc[:, OMNI_COLS['year']].astype(int),
        'doy':      raw.iloc[:, OMNI_COLS['doy']].astype(int),
        'hour':     raw.iloc[:, OMNI_COLS['hour']].astype(int),
        'Bz':       raw.iloc[:, OMNI_COLS['Bz']].astype(float),
        'Bt':       raw.iloc[:, OMNI_COLS['Bt']].astype(float),
        'By':       raw.iloc[:, OMNI_COLS['By']].astype(float),
        'speed':    raw.iloc[:, OMNI_COLS['speed']].astype(float),
        'density':  raw.iloc[:, OMNI_COLS['density']].astype(float),
        'pressure': raw.iloc[:, OMNI_COLS['pressure']].astype(float),
        'Dst':      raw.iloc[:, OMNI_COLS['Dst']].astype(float),
        'Kp':       raw.iloc[:, OMNI_COLS['Kp']].astype(float),
    })
    df['time'] = (
        pd.to_datetime(
            df['year'].astype(str) + df['doy'].astype(str).str.zfill(3),
            format='%Y%j'
        ) + pd.to_timedelta(df['hour'], unit='h')
    ).dt.tz_localize('UTC')
    df = df.set_index('time').drop(columns=['year', 'doy', 'hour'])

    # Replace fill-value sentinels
    for col, fv in OMNI_FILL.items():
        df.loc[df[col] >= fv * 0.99, col] = np.nan

    # Physical cleaning — identical to notebook Cell 9
    df['Kp']      = df['Kp'].clip(0, 90) / 10
    df['Bz']      = df['Bz'].clip(-150, 150)
    df['Bt']      = df['Bt'].clip(0, 150)
    df['By']      = df['By'].clip(-150, 150)
    df['speed']   = df['speed'].clip(200, 2000)
    df['density'] = df['density'].clip(0, 200)
    df['pressure']= df['pressure'].clip(0, 100)
    df['Dst']     = df['Dst'].clip(-600, 100)
    return df


@st.cache_data(show_spinner='Extracting storm window from OMNI2 (first time only)...')
def load_storm_window(storm_name: str) -> pd.DataFrame:
    """Load and engineer features for a historical storm window.

    First call reads from OMNI2 (~30 s) and saves a small CSV cache.
    Subsequent calls load from the CSV (<1 s).

    Kp handling mirrors notebook Cell 9:
        OMNI2 stores Kp×10 (valid range 0–90).
        clip(0, 90) / 10  →  0–9 scale used by the model.
    """
    storm      = STORMS[storm_name]
    storms_dir = DATA / 'storms'
    safe_name  = ''.join(c if c.isalnum() else '_' for c in storm_name)[:40].rstrip('_')
    csv_path   = storms_dir / f'{safe_name}.csv'

    if csv_path.exists():
        df = pd.read_csv(csv_path, index_col='time', parse_dates=True)
        if df.index.tzinfo is None:
            df.index = df.index.tz_localize('UTC')
        # Stale-cache guard: old code left Kp on the 0–90 OMNI2 scale.
        # If max Kp > 9 the file is from the old buggy version — regenerate.
        if 'Kp' in df.columns and df['Kp'].max() <= 9.0:
            return df
        # else: fall through and regenerate below

    # Need LOOKBACK hours before the display window for the LSTM context
    start_load = pd.Timestamp(storm['start'], tz='UTC') - pd.Timedelta(hours=LOOKBACK + 6)
    end_load   = pd.Timestamp(storm['end'],   tz='UTC') + pd.Timedelta(hours=6)

    omni_path = DATA / 'omni2_all_years.dat.txt'
    if omni_path.exists():
        # ── Local OMNI2 file path (fast) ─────────────────────────────────────
        raw = pd.read_csv(omni_path, sep=r'\s+', header=None, dtype=np.float32)
        df = pd.DataFrame({
            'year':     raw.iloc[:, OMNI_COLS['year']].astype(int),
            'doy':      raw.iloc[:, OMNI_COLS['doy']].astype(int),
            'hour':     raw.iloc[:, OMNI_COLS['hour']].astype(int),
            'Bz':       raw.iloc[:, OMNI_COLS['Bz']].astype(float),
            'Bt':       raw.iloc[:, OMNI_COLS['Bt']].astype(float),
            'By':       raw.iloc[:, OMNI_COLS['By']].astype(float),
            'speed':    raw.iloc[:, OMNI_COLS['speed']].astype(float),
            'density':  raw.iloc[:, OMNI_COLS['density']].astype(float),
            'pressure': raw.iloc[:, OMNI_COLS['pressure']].astype(float),
            'Dst':      raw.iloc[:, OMNI_COLS['Dst']].astype(float),
            'Kp':       raw.iloc[:, OMNI_COLS['Kp']].astype(float),
        })
        df['time'] = (
            pd.to_datetime(
                df['year'].astype(str) + df['doy'].astype(str).str.zfill(3),
                format='%Y%j'
            ) + pd.to_timedelta(df['hour'], unit='h')
        ).dt.tz_localize('UTC')
        df = df.set_index('time').drop(columns=['year', 'doy', 'hour'])
        df = df[(df.index >= start_load) & (df.index <= end_load)]
        # Replace fill-value sentinels
        for col, fv in OMNI_FILL.items():
            df.loc[df[col] >= fv * 0.99, col] = np.nan
        # Physical cleaning (same as notebook Cell 9)
        df['Kp']      = df['Kp'].clip(0, 90) / 10
        df['Bz']      = df['Bz'].clip(-150, 150)
        df['Bt']      = df['Bt'].clip(0, 150)
        df['By']      = df['By'].clip(-150, 150)
        df['speed']   = df['speed'].clip(200, 2000)
        df['density'] = df['density'].clip(0, 200)
        df['pressure']= df['pressure'].clip(0, 100)
        df['Dst']     = df['Dst'].clip(-600, 100)
    else:
        # ── Fallback: fetch individual year files from NASA SPDF ──────────────
        # Works for any storm — no local OMNI2 download needed.
        years = sorted(set(range(start_load.year, end_load.year + 1)))
        frames = []
        for yr in years:
            try:
                frames.append(fetch_omni_year(yr))
            except RuntimeError as e:
                raise FileNotFoundError(
                    f'OMNI2 data for {yr} not available from NASA SPDF. '
                    f'The data may not be published yet (typical lag: 1–3 months). '
                    f'Details: {e}'
                )
        df = pd.concat(frames).sort_index()
        df = df[(df.index >= start_load) & (df.index <= end_load)]

    df = df.ffill(limit=6).bfill(limit=2)
    result = engineer_features(df)

    storms_dir.mkdir(exist_ok=True)
    result.to_csv(csv_path, index_label='time')
    return result


@st.cache_data(show_spinner='Running ensemble across storm timeline...')
def precompute_replay_ensemble(_ensemble, _scaler_X, _scaler_y, storm_name: str):
    storm_full = load_storm_window(storm_name)
    records = []

    for i in range(LOOKBACK, len(storm_full)):
        window = storm_full[FEATURE_COLS].iloc[i - LOOKBACK:i].values
        if np.any(np.isnan(window)):
            records.append({'pred_1h': np.nan, 'pred_3h': np.nan, 'pred_6h': np.nan})
            continue
        X           = _scaler_X.transform(window)
        X_t         = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
        current_dst = float(storm_full['Dst'].iloc[i])
        out         = _ensemble.predict(X_t, current_dst).cpu().numpy()
        pred        = _scaler_y.inverse_transform(out)[0]
        records.append({
            'pred_1h': float(pred[0]),
            'pred_3h': float(pred[1]),
            'pred_6h': float(pred[2]),
        })

    storm_display = storm_full.iloc[LOOKBACK:].copy()
    pred_df       = pd.DataFrame(records, index=storm_display.index)
    return storm_display, pred_df


@st.cache_data(show_spinner='Running weighted ensemble across storm timeline...')
def precompute_replay_weighted(_we, _scaler_X, _scaler_y, storm_name: str):
    storm_full = load_storm_window(storm_name)
    records = []
    for i in range(LOOKBACK, len(storm_full)):
        window = storm_full[FEATURE_COLS].iloc[i - LOOKBACK:i].values
        if np.any(np.isnan(window)):
            records.append({'pred_1h': np.nan, 'pred_3h': np.nan, 'pred_6h': np.nan})
            continue
        X_t  = torch.FloatTensor(_scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
        pred = _scaler_y.inverse_transform(_we.predict(X_t).reshape(1, -1))[0]
        records.append({'pred_1h': float(pred[0]), 'pred_3h': float(pred[1]), 'pred_6h': float(pred[2])})
    storm_display = storm_full.iloc[LOOKBACK:].copy()
    return storm_display, pd.DataFrame(records, index=storm_display.index)


@st.cache_data(show_spinner='Running stratified+weighted ensemble across storm timeline...')
def precompute_replay_stratified_weighted(_swe, _scaler_X, _scaler_y, storm_name: str):
    storm_full = load_storm_window(storm_name)
    records = []
    for i in range(LOOKBACK, len(storm_full)):
        window = storm_full[FEATURE_COLS].iloc[i - LOOKBACK:i].values
        if np.any(np.isnan(window)):
            records.append({'pred_1h': np.nan, 'pred_3h': np.nan, 'pred_6h': np.nan})
            continue
        X_t         = torch.FloatTensor(_scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
        current_dst = float(storm_full['Dst'].iloc[i])
        pred        = _scaler_y.inverse_transform(_swe.predict(X_t, current_dst).reshape(1, -1))[0]
        records.append({'pred_1h': float(pred[0]), 'pred_3h': float(pred[1]), 'pred_6h': float(pred[2])})
    storm_display = storm_full.iloc[LOOKBACK:].copy()
    return storm_display, pd.DataFrame(records, index=storm_display.index)


@st.cache_data(show_spinner='Running LSTM across storm timeline...')
def precompute_replay(_model, _scaler_X, _scaler_y, storm_name: str):
    """Batch-run the model for every hour in the storm window.
    Returns (storm_display_df, pred_df) where pred_df has columns pred_1h/3h/6h.
    The two dataframes share the same index.
    """
    storm_full = load_storm_window(storm_name)
    records = []

    for i in range(LOOKBACK, len(storm_full)):
        window = storm_full[FEATURE_COLS].iloc[i - LOOKBACK:i].values
        if np.any(np.isnan(window)):
            records.append({'pred_1h': np.nan, 'pred_3h': np.nan, 'pred_6h': np.nan})
            continue
        X   = _scaler_X.transform(window)
        X_t = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = _model(X_t).cpu().numpy()
        pred = _scaler_y.inverse_transform(out)[0]
        records.append({
            'pred_1h': float(pred[0]),
            'pred_3h': float(pred[1]),
            'pred_6h': float(pred[2]),
        })

    storm_display = storm_full.iloc[LOOKBACK:].copy()
    pred_df       = pd.DataFrame(records, index=storm_display.index)
    return storm_display, pred_df


def compute_storm_replay_mae(storm_display, pred_df):
    """Compute per-horizon MAE for the full storm window (for context card)."""
    maes = {}
    n = len(storm_display)
    for h, key in zip(HORIZONS, ['pred_1h', 'pred_3h', 'pred_6h']):
        errs = []
        for i in range(n - h):
            p = pred_df.iloc[i][key]
            a = float(storm_display['Dst'].iloc[i + h])
            if not np.isnan(p):
                errs.append(abs(p - a))
        maes[f'+{h}h'] = float(np.mean(errs)) if errs else float('nan')
    return maes

# ── Plotly charts ─────────────────────────────────────────────────────────────
DARK_BG  = '#0d1117'
PANEL_BG = '#161b22'
GRID_COL = '#2a2d35'

def make_layout(title, ytitle, xtitle='UTC Time', height=280):
    return dict(
        title=dict(text=title, font=dict(color='white', size=13)),
        paper_bgcolor=DARK_BG, plot_bgcolor=PANEL_BG,
        font=dict(color='white'),
        xaxis=dict(gridcolor=GRID_COL, tickfont=dict(color='white'), title=xtitle),
        yaxis=dict(gridcolor=GRID_COL, tickfont=dict(color='white'), title=ytitle),
        legend=dict(bgcolor='#1c2128', font=dict(color='white')),
        margin=dict(l=60, r=20, t=50, b=40),
        height=height,
    )

# ── Live dashboard charts ──────────────────────────────────────────────────────
# Distinct color per horizon for the past-forecast (backtest) traces
_TRACK_COLORS = {1: '#fbbf24', 3: '#fb923c', 6: '#f87171'}

def chart_dst(df, pred_dst, now_time, accuracy=None, track_df=None):
    if accuracy is None:
        accuracy = ACCURACY
    forecast_times = [now_time + pd.Timedelta(hours=h) for h in HORIZONS]

    # ±1 RMSE confidence band (RMSE is a good proxy for ±1σ prediction spread)
    rmse_vals = [accuracy[f'+{h}h']['RMSE'] for h in HORIZONS]
    upper = [float(p) + r for p, r in zip(pred_dst, rmse_vals)]
    lower = [float(p) - r for p, r in zip(pred_dst, rmse_vals)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Dst'], name='Observed Dst',
                             line=dict(color='#4fc3f7', width=2)))

    # Past forecasts — what the model predicted at each prior hour, plotted at
    # the time the prediction was *for*, so it lines up against Observed Dst.
    # track_df may reach further back than the displayed window (it needs
    # extra lookback padding) — clip to the chart's own range so the x-axis
    # doesn't stretch to accommodate it.
    if track_df is not None and len(track_df) > 0:
        display_start = df.index.min()
        for h in HORIZONS:
            col = f'pred_{h}h'
            if col not in track_df:
                continue
            target_times = track_df.index + pd.Timedelta(hours=h)
            mask = target_times >= display_start
            if not mask.any():
                continue
            target_times = target_times[mask]
            fig.add_trace(go.Scatter(
                x=target_times, y=track_df[col][mask],
                name=f'Past +{h}h forecast',
                mode='lines',
                line=dict(color=_TRACK_COLORS.get(h, '#fbbf24'), width=1.3, dash='dot'),
                opacity=0.6,
            ))

    # Confidence band — filled polygon upper→lower
    fig.add_trace(go.Scatter(
        x=forecast_times + forecast_times[::-1],
        y=upper + lower[::-1],
        fill='toself',
        fillcolor='rgba(251,191,36,0.12)',
        line=dict(color='rgba(0,0,0,0)'),
        name='±1σ uncertainty',
        hoverinfo='skip',
    ))

    fig.add_trace(go.Scatter(x=forecast_times, y=pred_dst, name='Forecast',
                             mode='lines+markers',
                             line=dict(color='#fbbf24', width=2, dash='dash'),
                             marker=dict(size=10, color='#fbbf24')))
    fig.add_hline(y=-50,  line=dict(color='#f59e0b', dash='dot', width=1))
    fig.add_hline(y=-100, line=dict(color='#ef4444', dash='dot', width=1))
    fig.add_vline(x=now_time.isoformat(), line=dict(color='white', dash='dash', width=1))
    fig.update_layout(**make_layout('Dst Index — Observed & Forecast  (shaded = ±1σ)', 'Dst (nT)'))
    return fig

def chart_bz(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Bz'], name='Bz',
                             fill='tozeroy', line=dict(color='white', width=1),
                             fillcolor='rgba(239,68,68,0.3)'))
    fig.add_hline(y=0, line=dict(color='gray', width=1))
    fig.update_layout(**make_layout('IMF Bz — Southward Bz Drives Storms', 'Bz (nT)'))
    return fig

def chart_speed(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['speed'], name='SW Speed',
                             fill='tozeroy', line=dict(color='#a78bfa', width=1.5),
                             fillcolor='rgba(167,139,250,0.2)'))
    fig.add_hline(y=500, line=dict(color='#fbbf24', dash='dot', width=1))
    fig.update_layout(**make_layout('Solar Wind Speed', 'Speed (km/s)'))
    return fig

def chart_vbs(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['VBs'], name='VBs',
                             fill='tozeroy', line=dict(color='#f97316', width=1.5),
                             fillcolor='rgba(249,115,22,0.3)'))
    fig.add_hline(y=1.0, line=dict(color='#fbbf24', dash='dot', width=1),
                  annotation_text='Active (1 mV/m)',
                  annotation_font_color='#fbbf24',
                  annotation_position='top right')
    fig.add_hline(y=3.0, line=dict(color='#ef4444', dash='dot', width=1),
                  annotation_text='Strong driving (3 mV/m)',
                  annotation_font_color='#ef4444',
                  annotation_position='top right')
    fig.update_yaxes(range=[0, max(df['VBs'].max() * 1.2, 1.5)])
    fig.update_layout(**make_layout('VBs Coupling Function — Energy Input to Magnetosphere', 'VBs (mV/m)'))
    return fig

# ── Storm Replay charts ───────────────────────────────────────────────────────
def chart_replay_dst(storm_df, pred_df, step):
    """Dst chart for replay.
    - Faded dotted line = full observed Dst (shows the future you haven't reached yet)
    - Bright solid line  = observed Dst up to cursor
    - Yellow dashed      = model forecast at cursor (+1h, +3h, +6h)
    - Green diamonds     = actual Dst at those forecast horizons (ground truth)
    """
    n            = len(storm_df)
    current_time = storm_df.index[step]
    row          = pred_df.iloc[step]

    fig = go.Figure()

    # Full actual Dst — faint reference so you can see what's coming
    fig.add_trace(go.Scatter(
        x=storm_df.index, y=storm_df['Dst'],
        name='Actual (full period)',
        line=dict(color='#4fc3f7', width=1, dash='dot'),
        opacity=0.22,
    ))

    # Observed up to cursor
    fig.add_trace(go.Scatter(
        x=storm_df.index[:step + 1], y=storm_df['Dst'].iloc[:step + 1],
        name='Observed Dst',
        line=dict(color='#4fc3f7', width=2.5),
    ))

    # Model forecast at cursor
    ft = [current_time + pd.Timedelta(hours=h) for h in HORIZONS]
    fv = [row['pred_1h'], row['pred_3h'], row['pred_6h']]
    fig.add_trace(go.Scatter(
        x=ft, y=fv,
        name='Model Forecast',
        mode='lines+markers',
        line=dict(color='#fbbf24', width=2, dash='dash'),
        marker=dict(size=12, color='#fbbf24', symbol='circle'),
    ))

    # Ground truth at forecast horizons
    at, av = [], []
    for h in HORIZONS:
        fi = step + h
        if fi < n:
            at.append(storm_df.index[fi])
            av.append(float(storm_df['Dst'].iloc[fi]))
    if at:
        fig.add_trace(go.Scatter(
            x=at, y=av,
            name='Actual (ground truth)',
            mode='markers',
            marker=dict(size=12, color='#4ade80', symbol='diamond'),
        ))

    fig.add_hline(y=-50,  line=dict(color='#f59e0b', dash='dot', width=1))
    fig.add_hline(y=-100, line=dict(color='#ef4444', dash='dot', width=1))
    fig.add_hline(y=-200, line=dict(color='#dc2626', dash='dot', width=1))
    fig.add_vline(x=current_time.isoformat(), line=dict(color='white', dash='dash', width=1.5))

    fig.update_layout(**make_layout(
        'Dst Index — Replay  (faint = full period · yellow = forecast · green = ground truth)',
        'Dst (nT)', height=360,
    ))
    return fig


def chart_replay_bz(storm_df, step):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=storm_df.index, y=storm_df['Bz'],
        line=dict(color='rgba(255,255,255,0.15)', width=1), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=storm_df.index[:step + 1], y=storm_df['Bz'].iloc[:step + 1],
        name='Bz', fill='tozeroy',
        line=dict(color='white', width=1.5),
        fillcolor='rgba(239,68,68,0.3)',
    ))
    fig.add_hline(y=0, line=dict(color='gray', width=1))
    fig.add_vline(x=storm_df.index[step].isoformat(), line=dict(color='white', dash='dash', width=1.2))
    fig.update_layout(**make_layout('IMF Bz', 'Bz (nT)', height=240))
    return fig


def chart_replay_speed(storm_df, step):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=storm_df.index, y=storm_df['speed'],
        line=dict(color='rgba(167,139,250,0.15)', width=1), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=storm_df.index[:step + 1], y=storm_df['speed'].iloc[:step + 1],
        name='SW Speed', fill='tozeroy',
        line=dict(color='#a78bfa', width=1.5),
        fillcolor='rgba(167,139,250,0.2)',
    ))
    fig.add_hline(y=500, line=dict(color='#fbbf24', dash='dot', width=1),
                  annotation_text='500 km/s', annotation_font_color='#fbbf24',
                  annotation_position='top right')
    fig.add_vline(x=storm_df.index[step].isoformat(), line=dict(color='white', dash='dash', width=1.2))
    fig.update_layout(**make_layout('Solar Wind Speed', 'Speed (km/s)', height=240))
    return fig


def chart_replay_vbs(storm_df, step):
    ymax = max(float(storm_df['VBs'].max()) * 1.1, 1.5)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=storm_df.index, y=storm_df['VBs'],
        line=dict(color='rgba(249,115,22,0.15)', width=1), showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=storm_df.index[:step + 1], y=storm_df['VBs'].iloc[:step + 1],
        name='VBs', fill='tozeroy',
        line=dict(color='#f97316', width=1.5),
        fillcolor='rgba(249,115,22,0.3)',
    ))
    fig.add_hline(y=1.0, line=dict(color='#fbbf24', dash='dot', width=1),
                  annotation_text='1 mV/m', annotation_font_color='#fbbf24',
                  annotation_position='top right')
    fig.add_hline(y=3.0, line=dict(color='#ef4444', dash='dot', width=1),
                  annotation_text='3 mV/m', annotation_font_color='#ef4444',
                  annotation_position='top right')
    fig.add_vline(x=storm_df.index[step].isoformat(), line=dict(color='white', dash='dash', width=1.2))
    fig.update_yaxes(range=[0, ymax])
    fig.update_layout(**make_layout('VBs Coupling', 'VBs (mV/m)', height=240))
    return fig

# ── Accuracy metrics ──────────────────────────────────────────────────────────
ACCURACY = {
    '+1h': {'MAE': 2.8,  'RMSE': 4.7,  'R²': 0.948, 'Storm MAE': 8.4,  'Precision': '88.3%', 'Recall': '88.3%', 'F1': 0.883},
    '+3h': {'MAE': 5.4,  'RMSE': 8.5,  'R²': 0.829, 'Storm MAE': 16.7, 'Precision': '79.1%', 'Recall': '74.3%', 'F1': 0.766},
    '+6h': {'MAE': 7.0,  'RMSE': 11.5, 'R²': 0.688, 'Storm MAE': 25.7, 'Precision': '70.8%', 'Recall': '59.2%', 'F1': 0.645},
}

# Populated at runtime from ensemble_model.pt if available; these are notebook benchmarks.
ACCURACY_ENSEMBLE_DEFAULT = {
    '+1h': {'MAE': 4.3,  'RMSE': 6.1,  'R²': 0.921, 'Storm MAE': 13.6},
    '+3h': {'MAE': 5.5,  'RMSE': 8.8,  'R²': 0.820, 'Storm MAE': 16.2},
    '+6h': {'MAE': 6.6,  'RMSE': 10.9, 'R²': 0.701, 'Storm MAE': 20.1},
}

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1rem; }
    .metric-card {
        background: #161b22;
        border: 1px solid #2a2d35;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
    }
    .storm-badge {
        border-radius: 6px;
        padding: 10px 18px;
        font-size: 22px;
        font-weight: bold;
        text-align: center;
        width: 100%;
    }
    .replay-badge {
        border-radius: 6px;
        padding: 6px 12px;
        font-size: 16px;
        font-weight: bold;
        text-align: center;
        width: 100%;
    }
    .storm-info-card {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
        font-size: 14px;
        color: #8b949e;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)

# ── App title ──────────────────────────────────────────────────────────────────
st.markdown(
    '<div style="display:flex;align-items:baseline;gap:12px;flex-wrap:wrap;margin-bottom:2px;">'
    '<span style="font-size:30px;font-weight:800;color:#e6edf3;">🛰 Geomagnetic Storm Predictor</span>'
    '<span style="font-size:13px;color:#8b949e;">live NOAA/DSCOVR solar-wind nowcast · CME outlook · main-phase intensity</span>'
    '</div>',
    unsafe_allow_html=True,
)

# ── Sidebar — model selector ───────────────────────────────────────────────────
with st.sidebar:
    st.header('Model B — Short-term')
    ensemble_available  = (DATA / 'ensemble_model.pt').exists()
    weighted_available  = (DATA / 'weighted_ensemble.pt').exists()
    strat_weighted_available = (DATA / 'stratified_weighted_ensemble.pt').exists()

    model_options = ['LSTM (Original)']
    if ensemble_available:
        model_options.append('Stratified Ensemble')
    if weighted_available:
        model_options.append('Weighted Ensemble (LSTM + Transformer + TCN)')
    if strat_weighted_available:
        model_options.append('Stratified + Weighted Ensemble')

    model_choice = st.radio(
        'Forecast model (+1h/+3h/+6h)',
        model_options,
        index=0,
        help=(
            '**LSTM**: single 2-layer LSTM with attention.\n\n'
            '**Stratified Ensemble**: three LSTMs routed by Dst regime — better on intense storms.\n\n'
            '**Weighted Ensemble**: LSTM + Transformer + TCN combined with learned per-horizon weights — best overall accuracy.\n\n'
            '**Stratified + Weighted Ensemble**: regime-routed (like Stratified) *and* each regime is itself an '
            'LSTM+Transformer+TCN blend (like Weighted) — best +1h accuracy and best Storm MAE of all four variants.'
        ),
    )

    if not ensemble_available:
        st.info('Run **`ensemble_model.ipynb`** to unlock Stratified Ensemble.', icon='ℹ️')
    if not weighted_available:
        st.info('Run **`weighted_ensemble.ipynb`** to unlock Weighted Ensemble.', icon='ℹ️')
    if not strat_weighted_available:
        st.info('Run **`stratified_weighted_ensemble.ipynb`** to unlock Stratified + Weighted Ensemble.', icon='ℹ️')

    USE_ENSEMBLE  = (model_choice == 'Stratified Ensemble')
    USE_WEIGHTED  = (model_choice == 'Weighted Ensemble (LSTM + Transformer + TCN)')
    USE_STRAT_WEIGHTED = (model_choice == 'Stratified + Weighted Ensemble')

    st.divider()
    st.header('Model A — Early Warning')
    model_a_available = (DATA / 'model_a.pt').exists()
    USE_MODEL_A = st.toggle(
        'Enable (+6h/+12h/+24h)',
        value=model_a_available,
        disabled=not model_a_available,
        help='Solar wind only model. Warns of incoming storms before Dst drops.',
    )
    if not model_a_available:
        st.info('Run **`model_a.ipynb`** to enable early warning.', icon='ℹ️')

    st.divider()
    st.header('CME Outlook')
    USE_XRAY_CME = st.toggle(
        'Include X-ray flare data',
        value=False,
        help=(
            'Adds GOES X-ray flare association as a model feature. Tested improvement is small and '
            'severity-only (~42.0 → 40.9 nT MAE, no change to storm-probability accuracy) — '
            'off by default. See docs/CME_OUTLOOK.md for the full evaluation.'
        ),
    )

    st.divider()
    st.caption('NOAA SWPC · NASA OMNI2 · LSTM · PyTorch')

MODEL_LABEL = {
    True:  'Stratified Ensemble',
    False: 'LSTM (Original)',
}
if USE_STRAT_WEIGHTED:
    _caption_model = 'Stratified + Weighted Ensemble'
elif USE_WEIGHTED:
    _caption_model = 'Weighted Ensemble (LSTM + Transformer + TCN)'
elif USE_ENSEMBLE:
    _caption_model = 'Stratified Ensemble'
else:
    _caption_model = 'LSTM (Original)'
st.caption(f'Live solar wind data from NOAA SWPC · **{_caption_model}** · Dst forecast at +1h, +3h, +6h')

# ── Load model ────────────────────────────────────────────────────────────────
weighted_model, ensemble_model, strat_weighted_model, model = None, None, None, None
ACCURACY_ACTIVE = {}

def _merge_accuracy(stored_acc: dict) -> dict:
    """Merges a checkpoint's stored per-horizon accuracy over the hardcoded
    defaults. Some checkpoints save the R² key as ASCII 'R2' instead of the
    unicode 'R²' the display code reads — without normalising, the merge keeps
    both keys and the stale default silently wins. Mirrors load_model()'s fix."""
    if not stored_acc:
        return ACCURACY_ENSEMBLE_DEFAULT
    merged = {}
    for k, v in stored_acc.items():
        v = dict(v)
        if 'R2' in v and 'R²' not in v:
            v['R²'] = v.pop('R2')
        merged[k] = {**ACCURACY_ENSEMBLE_DEFAULT.get(k, {}), **v}
    return merged

if USE_STRAT_WEIGHTED:
    try:
        strat_weighted_model, scaler_X, scaler_y, _acc = load_stratified_weighted_ensemble()
        ACCURACY_ACTIVE = _merge_accuracy(_acc)
    except FileNotFoundError:
        st.error('`data/stratified_weighted_ensemble.pt` not found. Run `stratified_weighted_ensemble.ipynb` first.')
        st.stop()
elif USE_WEIGHTED:
    try:
        weighted_model, scaler_X, scaler_y, _acc = load_weighted_ensemble()
        ACCURACY_ACTIVE = _merge_accuracy(_acc)
    except FileNotFoundError:
        st.error('`data/weighted_ensemble.pt` not found. Run `weighted_ensemble.ipynb` first.')
        st.stop()
elif USE_ENSEMBLE:
    try:
        ensemble_model, scaler_X, scaler_y, _acc = load_ensemble_model()
        ACCURACY_ACTIVE = _merge_accuracy(_acc)
    except FileNotFoundError:
        st.error('`data/ensemble_model.pt` not found. Run `ensemble_model.ipynb` first.')
        st.stop()
else:
    try:
        model, scaler_X, scaler_y, ACCURACY = load_model()
        ACCURACY_ACTIVE = ACCURACY
    except FileNotFoundError:
        st.error('`data/storm_model.pt` not found. Train the model first using `storm_prediction.ipynb`.')
        st.stop()

# ── Load Model A (early warning, independent of B choice) ─────────────────────
model_a, scaler_Xa, scaler_ya, accuracy_a = None, None, None, {}
if USE_MODEL_A:
    try:
        model_a, scaler_Xa, scaler_ya, accuracy_a = load_model_a()
    except Exception as e:
        st.warning(f'Model A could not be loaded: {e}')
        USE_MODEL_A = False

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_live, tab_replay, tab_cme_watch, tab_archive = st.tabs(
    ['🔴 Live Dashboard', '⚡ Storm Replay', '🛰️ CME Watch', '📁 Archive']
)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
with tab_live:
    # Triggers a script rerun every 5 minutes so fetch_live_data's cache
    # (ttl=300s) actually gets re-hit — without this, the page only refreshes
    # when a widget is interacted with, so data goes stale silently.
    st_autorefresh(interval=300_000, key='live_data_autorefresh')

    with st.spinner('Fetching live solar wind data from NOAA...'):
        try:
            df, data_meta = fetch_live_data()
        except Exception as e:
            st.error(f'Failed to fetch NOAA data: {e}')
            st.stop()

    if len(df) < LOOKBACK:
        st.error(f'Not enough data for prediction. Need {LOOKBACK} hours, got {len(df)}.')
        st.stop()

    # df carries extra padding so the backtest track can cover the whole chart;
    # df_display is the trimmed window actually shown on the charts.
    display_cutoff = df.index[-1] - pd.Timedelta(hours=DISPLAY_HOURS)
    df_display = df[df.index >= display_cutoff]

    if USE_STRAT_WEIGHTED:
        pred_dst = run_stratified_weighted_prediction(strat_weighted_model, scaler_X, scaler_y, df)

        def _track_predict(window, current_dst):
            X_t = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
            out = strat_weighted_model.predict(X_t, current_dst)
            return scaler_y.inverse_transform(out.reshape(1, -1))[0]
    elif USE_WEIGHTED:
        pred_dst = run_weighted_prediction(weighted_model, scaler_X, scaler_y, df)

        def _track_predict(window, current_dst):
            X_t = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
            return scaler_y.inverse_transform(weighted_model.predict(X_t).reshape(1, -1))[0]
    elif USE_ENSEMBLE:
        pred_dst = run_ensemble_prediction(ensemble_model, scaler_X, scaler_y, df)

        def _track_predict(window, current_dst):
            X_t = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
            out = ensemble_model.predict(X_t, current_dst).cpu().numpy()
            return scaler_y.inverse_transform(out)[0]
    else:
        pred_dst = run_prediction(model, scaler_X, scaler_y, df)

        def _track_predict(window, current_dst):
            X_t = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                out = model(X_t).cpu().numpy()
            return scaler_y.inverse_transform(out)[0]

    track_df = compute_forecast_track(df, _track_predict)

    # Model A — early warning (+6h/+12h/+24h)
    pred_early = None
    if USE_MODEL_A and model_a is not None:
        try:
            pred_early = run_model_a_prediction(model_a, scaler_Xa, scaler_ya, df)
        except Exception:
            pred_early = None

    now_time = df.index[-1]          # last row with a complete feature set — the model's forecast anchor
    now_dst  = float(df['Dst'].iloc[-1])   # Dst as seen by the model at that anchor (may lag true_dst below)

    # True freshest Dst, read straight off NOAA — independent of solar-wind feed staleness
    true_dst_time  = data_meta['last_dst_time']
    true_dst_value = data_meta['last_dst_value']
    true_label, true_col = storm_label(true_dst_value)

    sw_time = min(data_meta['last_mag_time'], data_meta['last_plasma_time'])
    sw_lag  = data_meta['fetched_at'] - sw_time

    st.caption(
        f'Dst observed through: **{true_dst_time.strftime("%Y-%m-%d %H:%M UTC")}** '
        f'· Model input (needs full solar-wind row) as of: **{now_time.strftime("%H:%M UTC")}** '
        f'· Auto-refreshes every 5 minutes'
    )
    if sw_lag > pd.Timedelta(minutes=75):
        st.warning(
            f'NOAA\'s real-time solar wind feed (Bz / speed / density) hasn\'t updated since '
            f'**{sw_time.strftime("%Y-%m-%d %H:%M UTC")}** ({sw_lag.total_seconds() / 3600:.1f}h ago). '
            f'This is an upstream NOAA/DSCOVR outage — not a caching issue, the app is already reading '
            f'the live 1-minute feed and there is simply nothing newer published yet. '
            f'The forecast below is anchored on the last complete reading ({now_time.strftime("%H:%M UTC")}); '
            f'Dst itself is current.',
            icon='⚠️',
        )

    # ── Storm Alert Banner ────────────────────────────────────────────────────
    worst_idx = int(np.argmin(pred_dst))
    worst_dst = float(pred_dst[worst_idx])
    worst_h   = HORIZONS[worst_idx]

    # Probability of storm (Dst <= STORM_THRESHOLD) at each forecast horizon
    prob_dst  = [
        storm_probability(dst, ACCURACY_ACTIVE.get(f'+{h}h', {}).get('RMSE', 10.0))
        for h, dst in zip(HORIZONS, pred_dst)
    ]
    prob_line = ' &nbsp;·&nbsp; '.join(f'+{h}h: <b>{p:.0f}%</b>' for h, p in zip(HORIZONS, prob_dst))

    # Multi-day CME outlook — separate model, separate data source (LASCO
    # coronagraph catalog), folded into the same banner rather than a new one.
    try:
        cme_outlook = compute_cme_outlook(now_time, use_xray=USE_XRAY_CME)
    except Exception:
        cme_outlook = None

    try:
        append_record_entry(now_time, df)
    except Exception:
        pass  # record-keeping is best-effort — never break the dashboard over a disk/serialization issue

    if cme_outlook:
        co = cme_outlook
        co_label, co_color = storm_label(co['severity_dst'])
        cme_line = (
            f'<div style="font-size:13px;color:#a78bfa;margin-top:4px;">'
            f'🛰️ CME outlook: detected <b>{co["cme_time"].strftime("%b %d, %H:%M UTC")}</b> '
            f'&nbsp;|&nbsp; likely arrival <b>{co["arrival_time"].strftime("%b %d, %H:%M UTC")}</b> '
            f'(±{co["arrival_mae_h"]:.0f}h) &nbsp;|&nbsp; '
            f'<b>{co["probability"]*100:.0f}%</b> chance of storm (vs ~25% average for this CME type) '
            f'&nbsp;|&nbsp; if it hits: est. <b style="color:{co_color};">{co["severity_dst"]:+.0f} nT</b> '
            f'({co_label})'
            f'<div style="font-size:11px;color:#6b7280;">Based on automated real-time CME detection '
            f'(CACTus) — coarser than the offline-validated numbers; treat as directional, not precise. '
            f'{"Includes X-ray flare data." if USE_XRAY_CME else "X-ray flare data not included."}</div>'
            f'</div>'
        )
    else:
        cme_line = (
            '<div style="font-size:13px;color:#6b7280;margin-top:4px;">'
            '🛰️ CME outlook: no Earth-directed CME currently pending arrival'
            '</div>'
        )

    # Main-phase outlook — only appears once an initial-phase shock has actually
    # been detected in the live data (separate model, docs/MAIN_PHASE.md).
    try:
        mp = compute_main_phase_outlook(df)
    except Exception:
        mp = None

    try:
        _, expired_cmes = compute_cme_watchlist(now_time, use_xray=USE_XRAY_CME)
        archive_resolved_events(mp, expired_cmes)
    except Exception:
        pass  # archiving is best-effort — never break the dashboard over a disk/serialization issue

    # Once a storm has resolved (peaked + observed recovery) it's now in the
    # Archive tab — keep showing "recovering" for a short grace period on the
    # live banner, then drop it from the banner entirely rather than let it
    # linger for the full 72h onset-lookback window.
    mp_recovered_stale = (
        mp is not None and mp['resolved_from_data']
        and (now_time - mp['peak_time']).total_seconds() / 3600 > MP_ARCHIVE_GRACE_H
    )
    if mp_recovered_stale:
        mp = None

    if mp:
        mp_label, mp_color = storm_label(mp['intensity_dst'])
        if mp['resolved_from_data']:
            # Observed Dst already bottomed out and is recovering — trust that
            # over the original one-shot prediction rather than keep asserting
            # a future peak the live data has already contradicted. Still show
            # what the model had originally called at onset, for comparison.
            miss = abs(mp['intensity_dst'] - mp['predicted_intensity_dst'])
            recovery_note = ''
            if mp.get('recovery'):
                rec = mp['recovery']
                recovery_note = (
                    f' &nbsp;|&nbsp; est. recovery to quiet <b>{rec["recovery_time"].strftime("%b %d, %H:%M UTC")}</b> '
                    f'(±{rec["recovery_mae_h"]:.0f}h)'
                )
            timing = (f'peaked <b>{mp["peak_time"].strftime("%b %d, %H:%M UTC")}</b> (observed) — now recovering{recovery_note}'
                      f'<div style="font-size:12px;color:#8b949e;margin-top:2px;">'
                      f'onset-time prediction: <b>{mp["predicted_intensity_dst"]:+.0f} nT</b> '
                      f'by {mp["predicted_peak_time"].strftime("%b %d, %H:%M UTC")} '
                      f'&nbsp;→&nbsp; observed <b>{mp["intensity_dst"]:+.0f} nT</b> '
                      f'<span style="color:#6b7280;">(off by {miss:.0f} nT vs ±{mp["intensity_mae"]:.0f} typical)</span>'
                      f'</div>')
            verb, value_note = 'peaked at', ''
        elif mp['peak_passed']:
            timing = f'predicted peak (<b>{mp["peak_time"].strftime("%b %d, %H:%M UTC")}</b>) likely already passed'
            verb, value_note = 'expected', f' (±{mp["intensity_mae"]:.0f})'
        else:
            hrs_to_peak = (mp['peak_time'] - now_time).total_seconds() / 3600
            timing = (f'peak in ~<b>{hrs_to_peak:.0f}h</b> '
                      f'(<b>{mp["peak_time"].strftime("%b %d, %H:%M UTC")}</b> ±{mp["duration_mae"]:.0f}h)')
            verb, value_note = 'expected', f' (±{mp["intensity_mae"]:.0f})'
        mp_line = (
            f'<div style="font-size:13px;color:#f59e0b;margin-top:4px;">'
            f'🌩️ Main-phase outlook: storm onset detected <b>{mp["onset_time"].strftime("%b %d, %H:%M UTC")}</b> '
            f'(Dst {mp["onset_dst"]:+.0f} nT, {mp["onset_drop_rate"]:+.0f} nT/h) &nbsp;|&nbsp; '
            f'{verb} <b style="color:{mp_color};">{mp_label}</b> peak '
            f'<b style="color:{mp_color};">{mp["intensity_dst"]:+.0f} nT</b>{value_note} '
            f'&nbsp;|&nbsp; {timing}'
            f'<div style="font-size:11px;color:#6b7280;">Fires once a storm main phase begins — predicts how deep/long '
            f'it will get. AE imputed (no live feed).'
            f'{" Peak value shown is observed (actual); the model\'s original onset-time prediction is shown alongside it for comparison." if mp["resolved_from_data"] else ""}</div>'
            f'</div>'
        )
    else:
        mp_line = ''

    if worst_dst <= -200:
        alert_icon, alert_title = '🚨', 'EXTREME STORM ALERT'
    elif worst_dst <= -100:
        alert_icon, alert_title = '⚠️', 'INTENSE STORM WARNING'
    elif worst_dst <= -30:
        alert_icon, alert_title = '⚡', 'STORM WATCH'
    else:
        alert_icon, alert_title = None, None

    if alert_title:
        alert_label, alert_color = storm_label(worst_dst)
        eta_time   = now_time + pd.Timedelta(hours=worst_h)
        worst_prob = prob_dst[worst_idx]
        st.markdown(
            f'<div style="background:{alert_color}18;border:2px solid {alert_color};'
            f'border-radius:10px;padding:16px 20px;margin-bottom:16px;">'
            f'<div style="font-size:20px;font-weight:bold;color:{alert_color};">'
            f'{alert_icon} {alert_title}</div>'
            f'<div style="font-size:14px;color:#e6edf3;margin-top:6px;">'
            f'Model forecasts <b style="color:{alert_color};">{alert_label}</b> conditions '
            f'(<b>{worst_dst:+.0f} nT</b>) at <b>+{worst_h}h</b> '
            f'— estimated <b>{eta_time.strftime("%H:%M UTC")}</b> &nbsp;|&nbsp; '
            f'<b style="color:{alert_color};">{worst_prob:.0f}%</b> probability of storm '
            f'(Dst ≤ {STORM_THRESHOLD:.0f} nT)'
            f'</div>'
            f'<div style="font-size:13px;color:#8b949e;margin-top:4px;">P(storm): {prob_line}</div>'
            f'{cme_line}'
            f'{mp_line}'
            f'</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div style="background:#4ade8018;border:1px solid #4ade80;'
            'border-radius:10px;padding:12px 20px;margin-bottom:16px;">'
            '<span style="color:#4ade80;font-weight:bold;">✅ Quiet Conditions</span>'
            '<span style="color:#8b949e;font-size:14px;margin-left:12px;">'
            'No storm forecast in the next 6 hours.</span>'
            f'<div style="font-size:13px;color:#8b949e;margin-top:6px;">P(storm): {prob_line}</div>'
            f'{cme_line}'
            f'{mp_line}'
            '</div>',
            unsafe_allow_html=True,
        )

    # ── Model A early warning banner ──────────────────────────────────────────
    if pred_early is not None:
        worst_early_idx = int(np.argmin(pred_early))
        worst_early_dst = float(pred_early[worst_early_idx])
        worst_early_h   = HORIZONS_A[worst_early_idx]

        if worst_early_dst <= -50:
            ew_label, ew_color = storm_label(worst_early_dst)
            ew_time = now_time + pd.Timedelta(hours=worst_early_h)
            st.markdown(
                f'<div style="background:#a78bfa18;border:2px solid #a78bfa;'
                f'border-radius:10px;padding:14px 20px;margin-bottom:12px;">'
                f'<div style="font-size:16px;font-weight:bold;color:#a78bfa;">'
                f'🔭 EARLY WARNING — Model A (solar wind only)</div>'
                f'<div style="font-size:14px;color:#e6edf3;margin-top:6px;">'
                f'Forecasts <b style="color:{ew_color};">{ew_label}</b> conditions '
                f'(<b>{worst_early_dst:+.0f} nT</b>) at <b>+{worst_early_h}h</b> '
                f'— estimated <b>{ew_time.strftime("%H:%M UTC")}</b> &nbsp;|&nbsp; '
                f'+6h: {pred_early[0]:+.0f} · +12h: {pred_early[1]:+.0f} · +24h: {pred_early[2]:+.0f} nT'
                f'</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div style="background:#a78bfa0e;border:1px solid #a78bfa44;'
                'border-radius:10px;padding:10px 20px;margin-bottom:12px;">'
                '<span style="color:#a78bfa;font-weight:bold;">🔭 Early Warning (Model A)</span>'
                f'<span style="color:#8b949e;font-size:14px;margin-left:12px;">'
                f'No significant storm in next 24h &nbsp;|&nbsp; '
                f'+6h: {pred_early[0]:+.0f} · +12h: {pred_early[1]:+.0f} · +24h: {pred_early[2]:+.0f} nT'
                f'</span></div>',
                unsafe_allow_html=True,
            )

    st.subheader('Current Conditions')
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric('Dst (now)', f'{true_dst_value:+.0f} nT',
                   help=f'Disturbance Storm Time index — observed {true_dst_time.strftime("%H:%M UTC")}')
        _kp_med, _kp_p10, _kp_p90 = expected_kp(true_dst_value)
        st.markdown(
            f'<div class="storm-badge" style="background:{true_col}22;color:{true_col};border:1px solid {true_col}">{true_label}</div>'
            f'<div style="font-size:12px;color:#8b949e;margin-top:4px;" '
            f'title="Empirical Kp distribution at this Dst level, from OMNI2 1963-2026 (not a formula)">'
            f'~Kp {_kp_med:.1f} <span style="color:#6b7280;">({_kp_p10:.1f}–{_kp_p90:.1f})</span></div>',
            unsafe_allow_html=True,
        )

    with c2:
        bz_now = float(df['Bz'].iloc[-1])
        st.metric('IMF Bz', f'{bz_now:+.1f} nT', help='Negative = southward = storm driver')

    with c3:
        spd_now = float(df['speed'].iloc[-1])
        st.metric('SW Speed', f'{spd_now:.0f} km/s')

    with c4:
        den_now = float(df['density'].iloc[-1])
        st.metric('SW Density', f'{den_now:.1f} n/cc')

    with c5:
        vbs_now = float(df['VBs'].iloc[-1])
        vbs_label = 'Active' if vbs_now > 1.0 else 'Quiet'
        vbs_str = f'{vbs_now:.3f} mV/m' if vbs_now >= 0.001 else f'{vbs_now:.2e} mV/m'
        st.metric('VBs', vbs_str, delta=vbs_label,
                  help='Solar wind-magnetosphere coupling. >1 mV/m = active driving')

    st.divider()

    # ── Model B short-term forecast ───────────────────────────────────────────
    st.subheader('Dst Forecast — Model B  (+1h / +3h / +6h)')
    f1, f2, f3 = st.columns(3)

    for col, h, dst, prob in zip([f1, f2, f3], HORIZONS, pred_dst, prob_dst):
        label, color = storm_label(dst)
        kp_med, kp_p10, kp_p90 = expected_kp(dst)
        with col:
            st.metric(f'+{h}h', f'{dst:+.0f} nT')
            st.markdown(
                f'<div class="storm-badge" style="background:{color}22;color:{color};border:1px solid {color}">'
                f'{label}</div>'
                f'<div style="font-size:12px;color:#8b949e;margin-top:4px;" '
                f'title="Empirical Kp distribution at this Dst level, from OMNI2 1963-2026 (not a formula)">'
                f'~Kp {kp_med:.1f} <span style="color:#6b7280;">({kp_p10:.1f}–{kp_p90:.1f})</span></div>',
                unsafe_allow_html=True,
            )
            st.progress(min(max(prob / 100.0, 0.0), 1.0), text=f'P(storm, Dst ≤ {STORM_THRESHOLD:.0f} nT): {prob:.0f}%')

    # ── Model A early warning forecast ────────────────────────────────────────
    if pred_early is not None:
        st.subheader('Early Warning — Model A  (+6h / +12h / +24h)')
        e1, e2, e3 = st.columns(3)
        for col, h, dst in zip([e1, e2, e3], HORIZONS_A, pred_early):
            label, color = storm_label(dst)
            with col:
                st.metric(f'+{h}h', f'{dst:+.0f} nT')
                st.markdown(
                    f'<div class="storm-badge" style="background:{color}22;color:{color};'
                    f'border:1px solid {color};opacity:0.85">{label}</div>',
                    unsafe_allow_html=True,
                )
        # +6h agreement check
        agree_diff = abs(float(pred_dst[2]) - float(pred_early[0]))
        if agree_diff < 15:
            st.success(f'+6h agreement: Model B {pred_dst[2]:+.0f} nT vs Model A {pred_early[0]:+.0f} nT — high confidence ({agree_diff:.0f} nT diff)')
        elif agree_diff < 40:
            st.warning(f'+6h divergence: Model B {pred_dst[2]:+.0f} nT vs Model A {pred_early[0]:+.0f} nT — moderate uncertainty ({agree_diff:.0f} nT diff)')
        else:
            st.error(f'+6h strong disagreement: Model B {pred_dst[2]:+.0f} nT vs Model A {pred_early[0]:+.0f} nT — high uncertainty ({agree_diff:.0f} nT diff)')

    st.divider()

    st.subheader('Solar Wind & Forecast Charts')
    st.plotly_chart(chart_dst(df_display, pred_dst, now_time, ACCURACY_ACTIVE, track_df), use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(chart_bz(df_display), use_container_width=True)
        st.plotly_chart(chart_speed(df_display), use_container_width=True)
    with col_r:
        st.plotly_chart(chart_vbs(df_display), use_container_width=True)

    st.divider()

    st.subheader(f'Model Accuracy — {_caption_model} (Test Set: 2020–2026)')
    tab1, tab2, tab3 = st.tabs(['+1h Forecast', '+3h Forecast', '+6h Forecast'])

    for t, horizon in zip([tab1, tab2, tab3], ['+1h', '+3h', '+6h']):
        m = ACCURACY_ACTIVE.get(horizon, ACCURACY_ENSEMBLE_DEFAULT.get(horizon, {}))
        with t:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric('MAE',       f'{m["MAE"]} nT')
            a2.metric('RMSE',      f'{m["RMSE"]} nT')
            a3.metric('R²',        f'{m["R²"]:.3f}')
            a4.metric('Storm MAE', f'{m["Storm MAE"]} nT', help='MAE on Dst < -50 nT hours only')

            if not USE_ENSEMBLE and not USE_WEIGHTED and not USE_STRAT_WEIGHTED:
                b1, b2, b3 = st.columns(3)
                b1.metric('Precision', m['Precision'], help='Of storms predicted, how many were real')
                b2.metric('Recall',    m['Recall'],    help='Of real storms, how many did we catch')
                b3.metric('F1 Score',  f'{m["F1"]:.3f}')

    st.divider()

    with st.expander('NOAA Geomagnetic Storm Scale Reference'):
        st.markdown("""
| Level | Dst threshold | Effects |
|---|---|---|
| **Quiet** | > -30 nT | No impact |
| **Weak G1** | -30 to -50 nT | Minor power grid fluctuations |
| **Moderate G2** | -50 to -100 nT | Power systems alerts, HF radio disruption |
| **Intense G3** | -100 to -200 nT | Voltage corrections, satellite drag increases |
| **Extreme G4+** | < -200 nT | Widespread power outages, GPS failure, auroras at low latitudes |
""")

    if USE_STRAT_WEIGHTED:
        _model_desc = 'Stratified + Weighted Ensemble (3 regimes × [LSTM + Transformer + TCN], learned per-horizon weights)'
    elif USE_WEIGHTED:
        _model_desc = 'Weighted Ensemble (LSTM + Transformer + TCN · learned per-horizon meta-weights)'
    elif USE_ENSEMBLE:
        _model_desc = 'Stratified Ensemble (3 × LSTM, routed by Dst regime)'
    else:
        _model_desc = '2-layer LSTM with attention'
    st.caption(f'Model: {_model_desc} · Trained on NASA OMNI2 1966–2020 · Data: NOAA SWPC')

# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — STORM REPLAY
# ════════════════════════════════════════════════════════════════════════════════
with tab_replay:
    st.subheader('⚡ Historical Storm Replay')
    st.markdown(
        'Select a famous geomagnetic storm and watch the LSTM predict hour by hour '
        'as the storm builds, peaks, and recovers — then compare the forecast to what actually happened.'
    )

    # ── Session state initialisation ──────────────────────────────────────────
    for key, default in [
        ('replay_step',    0),
        ('replay_playing', False),
        ('replay_storm',   None),
        ('replay_speed',   'Normal (0.3 s)'),
    ]:
        if key not in st.session_state:
            st.session_state[key] = default

    # ── Storm selector ────────────────────────────────────────────────────────
    selected_storm = st.selectbox(
        'Select storm event',
        list(STORMS.keys()),
        index=0,
        key='storm_selector',
    )

    # Reset animation when a different storm is chosen
    if selected_storm != st.session_state.replay_storm:
        st.session_state.replay_storm   = selected_storm
        st.session_state.replay_step    = 0
        st.session_state.replay_playing = False

    info = STORMS[selected_storm]
    st.markdown(
        f'<div class="storm-info-card">'
        f'📅 <b>{info["start"]}</b> — <b>{info["end"]}</b> &nbsp;|&nbsp; '
        f'🌩 Storm peak ≈ <b>{info["peak"]}</b><br>'
        f'{info["description"]}'
        f'</div>',
        unsafe_allow_html=True,
    )

    # ── Load data ─────────────────────────────────────────────────────────────
    omni_available = (DATA / 'omni2_all_years.dat.txt').exists()
    storms_dir     = DATA / 'storms'
    safe_name      = ''.join(c if c.isalnum() else '_' for c in selected_storm)[:40].rstrip('_')
    csv_cached     = (storms_dir / f'{safe_name}.csv').exists()

    if not omni_available and not csv_cached:
        st.warning(
            '⚠️ `data/omni2_all_years.dat.txt` not found and no cached extract exists. '
            'Download the OMNI2 file (see README) to enable Storm Replay.'
        )
        st.stop()

    try:
        if USE_STRAT_WEIGHTED:
            storm_display, pred_df = precompute_replay_stratified_weighted(
                strat_weighted_model, scaler_X, scaler_y, selected_storm)
        elif USE_WEIGHTED:
            storm_display, pred_df = precompute_replay_weighted(
                weighted_model, scaler_X, scaler_y, selected_storm)
        elif USE_ENSEMBLE:
            storm_display, pred_df = precompute_replay_ensemble(
                ensemble_model, scaler_X, scaler_y, selected_storm)
        else:
            storm_display, pred_df = precompute_replay(model, scaler_X, scaler_y, selected_storm)
    except Exception as e:
        st.error(f'Failed to prepare storm data: {e}')
        st.stop()

    if len(storm_display) == 0:
        st.error(
            'No data returned for this storm window. '
            'For the June 2026 storm, NASA SPDF may not have published the data yet '
            '(typical lag: 1-3 months). Try again later or select a different storm.'
        )
        st.stop()

    max_step = len(storm_display) - 1

    # Clamp step in case session state is stale from a previous longer storm
    if st.session_state.replay_step > max_step:
        st.session_state.replay_step = 0

    # ── Replay controls ───────────────────────────────────────────────────────
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.2, 1.2, 1.2, 1.2, 4])

    with ctrl1:
        play_btn = st.button(
            '▶ Play',
            disabled=st.session_state.replay_playing or st.session_state.replay_step >= max_step,
        )
    with ctrl2:
        pause_btn = st.button('⏸ Pause', disabled=not st.session_state.replay_playing)
    with ctrl3:
        reset_btn = st.button('⏮ Reset')
    with ctrl4:
        step_btn = st.button('⏭ +1 h')
    with ctrl5:
        SPEED_OPTIONS = {'Slow': 0.7, 'Normal': 0.3, 'Fast': 0.05}
        # Radio buttons register on a single click — sliders reset during rapid reruns
        speed_label = st.radio(
            'Speed',
            options=list(SPEED_OPTIONS.keys()),
            index=list(SPEED_OPTIONS.keys()).index(st.session_state.get('replay_speed_label', 'Normal')),
            horizontal=True,
            key='replay_speed_radio',
        )
        st.session_state.replay_speed_label = speed_label
        st.session_state.replay_speed_delay = SPEED_OPTIONS[speed_label]

    if play_btn:
        st.session_state.replay_playing = True
        st.rerun()
    if pause_btn:
        st.session_state.replay_playing = False
    if reset_btn:
        st.session_state.replay_step    = 0
        st.session_state.replay_playing = False
        st.rerun()
    if step_btn:
        st.session_state.replay_step    = min(st.session_state.replay_step + 1, max_step)
        st.session_state.replay_playing = False

    # ── Progress bar ──────────────────────────────────────────────────────────
    step         = st.session_state.replay_step
    current_time = storm_display.index[step]
    progress_pct = step / max(max_step, 1)

    st.progress(
        progress_pct,
        text=f'Hour {step + 1} / {max_step + 1}  —  **{current_time.strftime("%Y-%m-%d %H:%M UTC")}**',
    )

    st.divider()

    # ── Metrics at cursor ─────────────────────────────────────────────────────
    row         = pred_df.iloc[step]
    cur_dst     = float(storm_display['Dst'].iloc[step])
    cur_label, cur_color = storm_label(cur_dst)

    st.markdown('**Conditions at replay cursor:**')
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)

    with mc1:
        st.metric('Dst (observed)', f'{cur_dst:+.0f} nT')
        st.markdown(
            f'<div class="replay-badge" style="background:{cur_color}22;color:{cur_color};'
            f'border:1px solid {cur_color}">{cur_label}</div>',
            unsafe_allow_html=True,
        )

    for col_w, h, pred_key in zip([mc2, mc3, mc4], HORIZONS, ['pred_1h', 'pred_3h', 'pred_6h']):
        pred_val   = row[pred_key]
        future_idx = step + h
        actual_fut = (float(storm_display['Dst'].iloc[future_idx])
                      if future_idx <= max_step else None)

        plabel, pcolor = (storm_label(pred_val) if not np.isnan(pred_val)
                          else ('—', '#6b7280'))

        delta_str = None
        if actual_fut is not None and not np.isnan(pred_val):
            err = pred_val - actual_fut
            delta_str = f'err {err:+.1f} nT vs actual {actual_fut:+.0f} nT'

        with col_w:
            st.metric(
                f'+{h}h Forecast',
                f'{pred_val:+.0f} nT' if not np.isnan(pred_val) else '—',
                delta=delta_str,
                delta_color='off',
            )
            st.markdown(
                f'<div class="replay-badge" style="background:{pcolor}22;color:{pcolor};'
                f'border:1px solid {pcolor}">{plabel}</div>',
                unsafe_allow_html=True,
            )

    with mc5:
        bz_cur  = float(storm_display['Bz'].iloc[step])
        vbs_cur = float(storm_display['VBs'].iloc[step])
        spd_cur = float(storm_display['speed'].iloc[step])
        st.metric('IMF Bz',   f'{bz_cur:+.1f} nT')
        st.metric('SW Speed', f'{spd_cur:.0f} km/s')
        st.metric('VBs',      f'{vbs_cur:.2f} mV/m')

    st.divider()

    # ── Replay charts ─────────────────────────────────────────────────────────
    st.plotly_chart(chart_replay_dst(storm_display, pred_df, step), use_container_width=True)

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        st.plotly_chart(chart_replay_bz(storm_display, step),    use_container_width=True)
    with rc2:
        st.plotly_chart(chart_replay_speed(storm_display, step), use_container_width=True)
    with rc3:
        st.plotly_chart(chart_replay_vbs(storm_display, step),   use_container_width=True)

    # ── Storm-level accuracy card ─────────────────────────────────────────────
    with st.expander('📊 Model accuracy on this storm'):
        try:
            maes = compute_storm_replay_mae(storm_display, pred_df)
            am1, am2, am3 = st.columns(3)
            for col_m, h in zip([am1, am2, am3], ['+1h', '+3h', '+6h']):
                typ = ACCURACY_ACTIVE.get(h, ACCURACY_ENSEMBLE_DEFAULT.get(h, {})).get('MAE')
                col_m.metric(
                    f'{h} MAE (this storm)', f'{maes[h]:.1f} nT',
                    help=(f'Typical test-set {h} MAE for {_caption_model}: {typ} nT'
                          if typ is not None else None),
                )
            st.caption(
                f'Storm MAE is computed across the full replay window for the **{_caption_model}** model. '
                'It tends to be higher than the overall test-set MAE because '
                'extreme storms are harder to predict precisely.'
            )
        except Exception:
            st.info('Accuracy summary will appear once data is loaded.')

    # Animation loop
    if st.session_state.replay_playing:
        time.sleep(st.session_state.get('replay_speed_delay', 0.3))
        new_step = st.session_state.replay_step + 1
        if new_step > max_step:
            st.session_state.replay_playing = False
        else:
            st.session_state.replay_step = new_step
        st.rerun()

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — CME WATCH (every currently-tracked CME, not just the top banner pick)
# ════════════════════════════════════════════════════════════════════════════════
with tab_cme_watch:
    st.markdown('#### 🛰️ All Currently Tracked CMEs')
    st.caption(
        f'Every halo/partial-halo CME detected in the last {CME_CANDIDATE_DAYS} days whose predicted arrival '
        'window hasn\'t passed yet — not just the single highest-probability one shown in the banner. '
        'Sorted by soonest predicted arrival.'
    )
    try:
        watch_now = pd.Timestamp.now(tz='UTC')
        pending_cmes, _ = compute_cme_watchlist(watch_now, use_xray=USE_XRAY_CME)
    except Exception as e:
        pending_cmes = []
        st.error(f'Could not fetch CME watchlist: {e}')

    if not pending_cmes:
        st.info('No Earth-directed CMEs currently pending arrival.')
    else:
        rows = []
        for c in pending_cmes:
            label, _ = storm_label(c['severity_dst'])
            rows.append({
                'Detected': c['cme_time'].strftime('%b %d, %H:%M UTC'),
                'Likely Arrival': c['arrival_time'].strftime('%b %d, %H:%M UTC'),
                '± Arrival Error': f'{c["arrival_mae_h"]:.0f}h',
                'Storm Probability': f'{c["probability"]*100:.0f}%',
                'Est. Severity (Dst)': f'{c["severity_dst"]:+.0f} nT',
                'Category if it hits': label,
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        st.caption(
            'Based on automated real-time CME detection (CACTus) — coarser than the offline-validated '
            f'numbers; treat as directional, not precise. {"Includes" if USE_XRAY_CME else "Excludes"} X-ray '
            'flare data. Once a CME\'s predicted arrival window passes, it moves to the Archive tab.'
        )

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — ARCHIVE (storms that have resolved)
# ════════════════════════════════════════════════════════════════════════════════
with tab_archive:
    st.markdown('#### 📁 Archive')
    st.caption(
        'Storms that have concluded — archived once observed Dst has peaked and started recovering. '
        'Populated automatically from the Live Dashboard tab as storms resolve.'
    )
    archive_data = load_archive()

    st.markdown('##### 🌩️ Archived Storms')
    storms = archive_data.get('storms', [])
    if not storms:
        st.info('No resolved storms archived yet.')
    else:
        rows = []
        for s in sorted(storms, key=lambda x: x['onset_time'], reverse=True):
            label, _ = storm_label(s['intensity_dst'])
            miss = abs(s['intensity_dst'] - s['predicted_intensity_dst'])
            rec_time = s.get('recovery_time')
            rows.append({
                'Onset': pd.Timestamp(s['onset_time']).strftime('%b %d, %Y %H:%M UTC'),
                'Onset Dst': f'{s["onset_dst"]:+.0f} nT',
                'Peaked': pd.Timestamp(s['peak_time']).strftime('%b %d, %H:%M UTC'),
                'Observed Peak': f'{s["intensity_dst"]:+.0f} nT',
                'Category': label,
                'Duration to Peak': f'{s["duration_h"]:.0f}h',
                'Est. Recovery to Quiet': pd.Timestamp(rec_time).strftime('%b %d, %H:%M UTC') if rec_time else '—',
                'Onset-Time Prediction': f'{s["predicted_intensity_dst"]:+.0f} nT',
                'Prediction Miss': f'{miss:.0f} nT',
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption(
        'These are the model\'s original predictions at time of archiving, not verified against what actually '
        'happened — cross-check against the Storm Replay tab or records/ logs for ground truth.'
    )
