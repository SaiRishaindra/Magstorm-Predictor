"""
Pure prediction logic, extracted from app.py — no Streamlit dependency.

This module has zero `st.*` calls and can be imported from either the
Streamlit app (app.py does `from predictor_core import *`) or a headless
script (predict_and_store.py).

Extracted verbatim from app.py's lines 1-1176 plus the ACCURACY dicts
(originally around line 1675) — only change from the original: the
`@st.cache_data` / `@st.cache_resource` decorators have been removed (a
one-shot script doesn't need Streamlit's cache, and this module can't import
streamlit at all without breaking headless use).

IMPORTANT: after adding this file, run `streamlit run app.py` in the
predictor repo to confirm nothing was missed — this was extracted from a
partial read of app.py and should be verified, not trusted blindly.
"""
import json
import math
import pickle
import time
import warnings
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import socket

import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import urllib3.util.connection as _urllib3_conn

warnings.filterwarnings('ignore')

# Force IPv4-only DNS resolution for all outbound HTTP (requests/urllib3).
# Some environments (notably sandboxes) advertise IPv6 addresses that are
# actually unreachable — Python's socket/urllib3 stack tries addresses in
# getaddrinfo order with no IPv4/IPv6 racing (unlike curl's Happy Eyeballs),
# so each blackholed IPv6 candidate burns its full connect timeout before
# falling back to IPv4. With NOAA fetches retried up to 5x each, that alone
# can stall the app for minutes even though IPv4 connects instantly.
_urllib3_conn.allowed_gai_family = lambda: socket.AF_INET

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

# ── Altitude impact (Tier: finishing touches) ──────────────────────────────────
# Precomputed offline via NRLMSIS (pymsis) -- see scratchpad build_altitude_table.py.
# Not a runtime dependency: pymsis is a compiled Fortran package, too risky to add
# to the deployed app's requirements.txt. This is a pure JSON lookup instead.
ALTITUDE_TABLE_PATH = DATA / 'altitude_impact_table.json'

def load_altitude_table():
    if not ALTITUDE_TABLE_PATH.exists():
        return None
    with open(ALTITUDE_TABLE_PATH) as f:
        return json.load(f)

def leo_drag_ratios(kp: float, table=None):
    """Returns {altitude_km: density_ratio_vs_quiet} for the given Kp, linearly
    interpolated between the precomputed integer-Kp rows. Ratio is relative to
    Kp=1 (quiet) at the same altitude -- proportional to satellite drag increase."""
    table = table or load_altitude_table()
    if table is None:
        return {}
    kp_c = max(0, min(9, kp))
    lo, hi = int(kp_c), min(int(kp_c) + 1, 9)
    frac = kp_c - lo
    row_lo = table['ratios'][str(lo)]
    row_hi = table['ratios'][str(hi)]
    return {
        int(alt): round(row_lo[str(alt)] * (1 - frac) + row_hi[str(alt)] * frac, 2)
        for alt in table['altitudes_km']
    }

# Qualitative impact bands (not model-derived -- standard NOAA space-weather-scale
# domain knowledge, keyed to storm_label()'s category). Kept clearly separate from
# the quantitative LEO drag numbers above so the two are never confused.
ALTITUDE_BANDS_QUALITATIVE = [
    {'band': 'Ground (0 km)', 'mechanism': 'Geomagnetically induced currents (GICs) in power grids, driven by dB/dt at the surface'},
    {'band': 'Ionosphere D/E layer (60-150 km)', 'mechanism': 'HF radio absorption / blackout on the sunlit side, driven by solar X-ray flux and energetic particles'},
    {'band': 'LEO (200-2,000 km)', 'mechanism': 'Thermosphere heating increases atmospheric density -> satellite drag, orbit decay (see chart)'},
    {'band': 'GPS / MEO (~20,200 km)', 'mechanism': 'Ionospheric scintillation and TEC gradients degrade GNSS ranging accuracy'},
    {'band': 'GEO (~36,000 km)', 'mechanism': 'Energetic electron flux causes spacecraft surface/deep-dielectric charging'},
    {'band': 'Radiation belts (1,000-60,000 km)', 'mechanism': 'Relativistic electron flux enhancement can damage spacecraft electronics'},
]

# ── Alert delivery (Roadmap Tier 4) ─────────────────────────────────────────────
# Generic webhook interface -- posts a Slack-compatible JSON payload ({"text": ...}),
# which Slack, Discord (via its Slack-compatible webhook mode), and most generic
# webhook receivers (Zapier, Make, a custom endpoint) all accept directly. Needs
# ALERT_WEBHOOK_URL set as an environment variable to actually send anything --
# the threshold-checking logic below is independently useful/testable without it.
ALERT_MODEL_B_PROB_THRESHOLD = 70.0    # % chance of Dst <= STORM_THRESHOLD at any horizon
ALERT_MODEL_A_PROB_THRESHOLD = 60.0    # % chance of Dst <= model_a_threshold at any horizon
ALERT_CME_PROB_THRESHOLD     = 50.0    # % chance of storm from a pending CME

def check_alert_thresholds(prob_dst=None, horizons_b=None, prob_early=None, horizons_a=None,
                            cme_outlook=None, mp=None):
    """Returns a list of triggered-alert dicts, given the same signals shown on the
    Live Dashboard's Threat Board. Pure logic, no I/O -- independently testable."""
    alerts = []
    if prob_dst is not None and horizons_b is not None:
        for h, p in zip(horizons_b, prob_dst):
            if p >= ALERT_MODEL_B_PROB_THRESHOLD:
                alerts.append({
                    'source': 'Model B', 'severity': 'storm_probability',
                    'message': f'Model B: {p:.0f}% chance of storm (Dst <= {STORM_THRESHOLD} nT) at +{h}h',
                })
    if prob_early is not None and horizons_a is not None:
        for h, p in zip(horizons_a, prob_early):
            if p * 100 >= ALERT_MODEL_A_PROB_THRESHOLD:
                alerts.append({
                    'source': 'Model A', 'severity': 'early_warning',
                    'message': f'Model A early warning: {p*100:.0f}% chance of storm at +{h}h',
                })
    if cme_outlook and cme_outlook['probability'] * 100 >= ALERT_CME_PROB_THRESHOLD:
        alerts.append({
            'source': 'CME Outlook', 'severity': 'cme_pending',
            'message': (f'CME outlook: {cme_outlook["probability"]*100:.0f}% chance of storm, '
                        f'est. arrival {cme_outlook["arrival_time"].strftime("%b %d %H:%M UTC")}'),
        })
    if mp and not mp.get('resolved_from_data') and mp['intensity_dst'] <= MODERATE_THRESHOLD:
        alerts.append({
            'source': 'Main-Phase', 'severity': 'active_storm',
            'message': f'Main-phase storm in progress: predicted peak {mp["intensity_dst"]:+.0f} nT',
        })
    return alerts

def send_alert(alert: dict, webhook_url: str = None) -> bool:
    """Posts one alert to a generic (Slack-compatible) webhook. Returns True if sent.
    No-ops (returns False) if no webhook_url is configured -- callers should treat
    that as expected, not an error, until a webhook URL is actually set up."""
    import os
    webhook_url = webhook_url or os.environ.get('ALERT_WEBHOOK_URL')
    if not webhook_url:
        return False
    try:
        resp = requests.post(webhook_url, json={'text': f'🌩️ [{alert["source"]}] {alert["message"]}'}, timeout=10)
        return resp.status_code < 300
    except Exception:
        return False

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

def fetch_cme_catalog() -> pd.DataFrame:
    r = requests.get(CACTUS_LATEST_URL, timeout=30)
    r.raise_for_status()
    return parse_cactus_catalog(r.text)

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

def fetch_goes_flares() -> pd.Series:
    """Recent GOES X-ray flare peak flux (W/m^2), indexed by peak time.
    Only used when the X-ray flare feature is enabled — a small, real but
    modest improvement to severity estimates (see docs/CME_OUTLOOK.md)."""
    raw = fetch_json(NOAA_XRAY_FLARES)
    df = pd.DataFrame(raw)
    df['time'] = pd.to_datetime(df['max_time'], utc=True)
    return df.set_index('time')['max_xrlong'].astype(float).sort_index()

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
def load_recovery_model():
    with open(DATA / 'recovery_model.pkl', 'rb') as f:
        return pickle.load(f)

def load_main_phase_model():
    with open(DATA / 'main_phase_model.pkl', 'rb') as f:
        return pickle.load(f)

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


# ── Model A v2 — classifier reframe (Tier 1.3) ─────────────────────────────────
# The regression version above (EarlyWarnEnsemble) was retired: predicting the
# raw Dst value from solar-wind-only features is a much harder task than
# predicting Dst from Dst+Kp (Model B), and it showed at +24h -- R^2 was
# *negative* (worse than always predicting the mean). It was also trained on
# a corrupted OMNI2 parse (By/Bz/density read the wrong columns -- the same
# bug found and fixed elsewhere in this project). Reframed as a classifier
# predicting P(Dst <= -50 nT, i.e. Moderate-or-worse storm) at each horizon,
# retrained on the corrected data: AUC went from R^2 0.166/0.094/-0.053 to
# AUC 0.897/0.837/0.730 at +6h/+12h/+24h -- a genuinely large improvement,
# not just a reframing. See docs/ROADMAP.md Tier 1.3 and data/model_a_classifier.pt.
class EarlyWarnClassifierEnsemble:
    REGIMES = ['quiet', 'moderate', 'intense']

    def __init__(self, input_size, device='cpu'):
        self.device = device
        self.models = {r: StormLSTM(input_size).to(device) for r in self.REGIMES}

    def get_regime(self, vbs_6h, bz_3h):
        if vbs_6h >= VBS_INTENSE  or bz_3h <= BZ_INTENSE:  return 'intense'
        if vbs_6h >= VBS_MODERATE or bz_3h <= BZ_MODERATE: return 'moderate'
        return 'quiet'

    def predict_proba(self, x_tensor, vbs_6h, bz_3h):
        """Returns sigmoid probabilities [+6h, +12h, +24h] of Dst <= storm_threshold."""
        m = self.models[self.get_regime(vbs_6h, bz_3h)]
        m.eval()
        with torch.no_grad():
            return torch.sigmoid(m(x_tensor))

    def eval(self):
        for m in self.models.values(): m.eval()
        return self

    def load_state_dicts(self, states):
        for r, sd in states.items(): self.models[r].load_state_dict(sd)


# ── Accuracy tables (used by load_model()'s accuracy merge) ────────────────────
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

# ── Cached loaders ────────────────────────────────────────────────────────────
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


def load_ensemble_model():
    ckpt = torch.load(DATA / 'ensemble_model.pt', map_location=DEVICE, weights_only=False)
    ensemble = StratifiedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
    ensemble.load_state_dicts(ckpt['model_states'])
    ensemble.eval()
    return ensemble, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})

def load_weighted_ensemble():
    ckpt = torch.load(DATA / 'weighted_ensemble.pt', map_location=DEVICE, weights_only=False)
    we   = WeightedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
    we.load_checkpoint(ckpt)
    we.eval()
    return we, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})

def load_stratified_weighted_ensemble():
    ckpt = torch.load(DATA / 'stratified_weighted_ensemble.pt', map_location=DEVICE, weights_only=False)
    swe  = StratifiedWeightedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
    swe.load_checkpoint(ckpt)
    swe.eval()
    return swe, ckpt['scaler_X'], ckpt['scaler_y'], ckpt.get('accuracy', {})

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


def load_model_a_classifier():
    ckpt = torch.load(DATA / 'model_a_classifier.pt', map_location=DEVICE, weights_only=False)
    ew   = EarlyWarnClassifierEnsemble(input_size=len(ckpt['feature_cols']), device=DEVICE)
    ew.load_state_dicts(ckpt['model_states'])
    ew.eval()
    return ew, ckpt['scaler_X'], ckpt.get('storm_threshold', -50.0), ckpt.get('metrics', {})


def run_model_a_classifier_prediction(ew, scaler_X_a, df):
    """Returns P(Dst <= storm_threshold) at [+6h, +12h, +24h] -- solar-wind-only,
    no Dst/Kp input, so it can warn before the storm shows up in the indices."""
    window = df[FEATURE_COLS_A].iloc[-LOOKBACK:].values
    X_t    = torch.FloatTensor(scaler_X_a.transform(window)).unsqueeze(0).to(DEVICE)
    vbs_6h = float(df['VBs_6h'].iloc[-1])
    bz_3h  = float(df['Bz_3h'].iloc[-1])
    return ew.predict_proba(X_t, vbs_6h, bz_3h).cpu().numpy()[0]  # [+6h, +12h, +24h] probabilities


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
