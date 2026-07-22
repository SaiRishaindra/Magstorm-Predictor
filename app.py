from predictor_core import *
from streamlit_autorefresh import st_autorefresh
import streamlit as st
import plotly.graph_objects as go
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
    .block-container { padding-top: 3.5rem; }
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
    model_a_available = (DATA / 'model_a_classifier.pt').exists()
    USE_MODEL_A = st.toggle(
        'Enable (+6h/+12h/+24h)',
        value=model_a_available,
        disabled=not model_a_available,
        help=(
            'Solar wind only — no Dst/Kp input — so it can warn before Dst drops. '
            'Predicts P(storm, Dst ≤ -50 nT) at each horizon (AUC 0.90/0.84/0.73). '
            'Reframed from an earlier Dst-regression version whose +24h R² was negative.'
        ),
    )
    if not model_a_available:
        st.info('Run **`model_a.ipynb`** (Tier 1.3 classifier variant) to enable early warning.', icon='ℹ️')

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
# Two variants loaded together: the classifier (primary, actually validated -- AUC
# 0.90/0.84/0.73) for P(storm), and the regression version (secondary/de-emphasized
# display only) for a Dst value alongside it. The regression version's own R² is weak
# (negative at +24h -- see docs/ROADMAP.md Tier 1.3) so it's shown as a smaller, softer
# number under the probability rather than as the headline metric.
model_a, scaler_Xa, model_a_threshold, model_a_metrics = None, None, -50.0, {}
model_a_reg, scaler_Xa_reg, scaler_ya_reg = None, None, None
if USE_MODEL_A:
    try:
        model_a, scaler_Xa, model_a_threshold, model_a_metrics = load_model_a_classifier()
    except Exception as e:
        st.warning(f'Model A could not be loaded: {e}')
        USE_MODEL_A = False
    try:
        model_a_reg, scaler_Xa_reg, scaler_ya_reg, _ = load_model_a()
    except Exception:
        model_a_reg = None  # optional -- forecast cards fall back to probability-only if missing

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_live, tab_replay, tab_cme_watch, tab_archive, tab_altitude, tab_about = st.tabs(
    ['🔴 Live Dashboard', '⚡ Storm Replay', '🛰️ CME Watch', '📁 Archive',
     '🌐 Altitude Impact', 'ℹ️ About']
)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — LIVE DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
with tab_live:
    def _render_live_body():
        # Triggers a script rerun every 5 minutes so fetch_live_data's cache
        # (ttl=300s) actually gets re-hit — without this, the page only refreshes
        # when a widget is interacted with, so data goes stale silently.
        st_autorefresh(interval=300_000, key='live_data_autorefresh')

        with st.spinner('Fetching live solar wind data from NOAA...'):
            try:
                df, data_meta = fetch_live_data()
            except Exception as e:
                st.error(f'Failed to fetch NOAA data: {e}')
                return

        if len(df) < LOOKBACK:
            st.error(f'Not enough data for prediction. Need {LOOKBACK} hours, got {len(df)}.')
            return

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

        # Model A — early warning (+6h/+12h/+24h) — P(storm, Dst <= model_a_threshold) is the
        # primary, validated output. pred_early (a Dst value) is secondary/de-emphasized -- its
        # own regression R² is weak (see load comment above) so it's shown smaller, not as the headline.
        prob_early = None
        if USE_MODEL_A and model_a is not None:
            try:
                prob_early = run_model_a_classifier_prediction(model_a, scaler_Xa, df)
            except Exception:
                prob_early = None

        pred_early = None
        if USE_MODEL_A and model_a_reg is not None:
            try:
                pred_early = run_model_a_prediction(model_a_reg, scaler_Xa_reg, scaler_ya_reg, df)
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
            else:
                # Tier 1.1: per-group conformal interval when its measured empirical coverage is
                # trustworthy; otherwise fall back to the flat global MAE, marked low-confidence
                # rather than implying a precision the small calibration sample can't back up.
                conf = mp.get('conformal')
                if conf and conf.get('reliable'):
                    intensity_note = f' (±{conf["intensity_q80"]:.0f}, 80% interval)'
                    duration_note = f'±{conf["duration_q80"]:.0f}h'
                elif conf:
                    intensity_note = f' (±{conf["intensity_q80"]:.0f}, low-confidence — few similar storms in training)'
                    duration_note = f'±{conf["duration_q80"]:.0f}h (low-confidence)'
                else:
                    intensity_note = f' (±{mp["intensity_mae"]:.0f})'
                    duration_note = f'±{mp["duration_mae"]:.0f}h'

                if mp['peak_passed']:
                    timing = f'predicted peak (<b>{mp["peak_time"].strftime("%b %d, %H:%M UTC")}</b>) likely already passed'
                else:
                    hrs_to_peak = (mp['peak_time'] - now_time).total_seconds() / 3600
                    timing = (f'peak in ~<b>{hrs_to_peak:.0f}h</b> '
                              f'(<b>{mp["peak_time"].strftime("%b %d, %H:%M UTC")}</b> {duration_note})')
                verb, value_note = 'expected', intensity_note
            resolved_note = (
                " Peak value shown is observed (actual); the model's original onset-time "
                "prediction is shown alongside it for comparison."
            ) if mp["resolved_from_data"] else ""
            mp_line = (
                f'<div style="font-size:13px;color:#f59e0b;margin-top:4px;">'
                f'🌩️ Main-phase outlook: storm onset detected <b>{mp["onset_time"].strftime("%b %d, %H:%M UTC")}</b> '
                f'(Dst {mp["onset_dst"]:+.0f} nT, {mp["onset_drop_rate"]:+.0f} nT/h) &nbsp;|&nbsp; '
                f'{verb} <b style="color:{mp_color};">{mp_label}</b> peak '
                f'<b style="color:{mp_color};">{mp["intensity_dst"]:+.0f} nT</b>{value_note} '
                f'&nbsp;|&nbsp; {timing}'
                f'<div style="font-size:11px;color:#6b7280;">Fires once a storm main phase begins — predicts how deep/long '
                f'it will get. AE imputed (no live feed).'
                f'{resolved_note}</div>'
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
        # Model A predicts P(storm, Dst <= model_a_threshold) per horizon -- not a Dst value
        # (see predictor_core.py's EarlyWarnClassifierEnsemble docstring for why this replaced
        # the earlier Dst-regression version).
        if prob_early is not None:
            worst_early_idx = int(np.argmax(prob_early))
            worst_early_prob = float(prob_early[worst_early_idx])
            worst_early_h    = HORIZONS_A[worst_early_idx]
            prob_line_a = ' · '.join(f'+{h}h: {p*100:.0f}%' for h, p in zip(HORIZONS_A, prob_early))

            if worst_early_prob >= 0.5:
                ew_time = now_time + pd.Timedelta(hours=worst_early_h)
                st.markdown(
                    f'<div style="background:#a78bfa18;border:2px solid #a78bfa;'
                    f'border-radius:10px;padding:14px 20px;margin-bottom:12px;">'
                    f'<div style="font-size:16px;font-weight:bold;color:#a78bfa;">'
                    f'🔭 EARLY WARNING — Model A (solar wind only)</div>'
                    f'<div style="font-size:14px;color:#e6edf3;margin-top:6px;">'
                    f'<b style="color:#a78bfa;">{worst_early_prob*100:.0f}%</b> probability of storm '
                    f'(Dst ≤ {model_a_threshold:.0f} nT) at <b>+{worst_early_h}h</b> '
                    f'— estimated <b>{ew_time.strftime("%H:%M UTC")}</b> &nbsp;|&nbsp; '
                    f'P(storm): {prob_line_a}'
                    f'</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div style="background:#a78bfa0e;border:1px solid #a78bfa44;'
                    'border-radius:10px;padding:10px 20px;margin-bottom:12px;">'
                    '<span style="color:#a78bfa;font-weight:bold;">🔭 Early Warning (Model A)</span>'
                    f'<span style="color:#8b949e;font-size:14px;margin-left:12px;">'
                    f'No significant storm probability in next 24h &nbsp;|&nbsp; '
                    f'P(storm): {prob_line_a}'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )

        # ── Unified Threat Board — one at-a-glance summary of all 4 live signals ──
        # Purely additive: reads variables already computed above, doesn't touch
        # or reorder the existing per-model banners.
        st.markdown('##### 🎯 Current Threat Board')
        board_cols = st.columns(4)
        worst_label_tb, worst_color_tb = storm_label(worst_dst)
        with board_cols[0]:
            st.markdown(
                f'<div class="storm-info-card"><b>Model B (+{worst_h}h)</b><br>'
                f'<span style="color:{worst_color_tb};font-size:20px;font-weight:bold;">{worst_dst:+.0f} nT</span> '
                f'<span style="color:#8b949e;font-size:12px;">({worst_label_tb})</span></div>',
                unsafe_allow_html=True,
            )
        with board_cols[1]:
            if prob_early is not None:
                worst_early_prob_tb = float(np.max(prob_early))
                worst_h_a_tb = HORIZONS_A[int(np.argmax(prob_early))]
                st.markdown(
                    f'<div class="storm-info-card"><b>Model A Early Warning</b><br>'
                    f'<span style="color:#a78bfa;font-size:20px;font-weight:bold;">{worst_early_prob_tb*100:.0f}%</span> '
                    f'<span style="color:#8b949e;font-size:12px;">(+{worst_h_a_tb}h)</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="storm-info-card"><b>Model A Early Warning</b><br>'
                    '<span style="color:#6b7280;">Not available</span></div>',
                    unsafe_allow_html=True,
                )
        with board_cols[2]:
            if cme_outlook:
                cme_lbl_tb, cme_col_tb = storm_label(cme_outlook['severity_dst'])
                st.markdown(
                    f'<div class="storm-info-card"><b>CME Outlook</b><br>'
                    f'<span style="color:{cme_col_tb};font-size:20px;font-weight:bold;">{cme_outlook["probability"]*100:.0f}%</span> '
                    f'<span style="color:#8b949e;font-size:12px;">chance, est. {cme_outlook["severity_dst"]:+.0f} nT</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="storm-info-card"><b>CME Outlook</b><br>'
                    '<span style="color:#6b7280;">No pending CME</span></div>',
                    unsafe_allow_html=True,
                )
        with board_cols[3]:
            if mp:
                mp_lbl_tb, mp_col_tb = storm_label(mp['intensity_dst'])
                st.markdown(
                    f'<div class="storm-info-card"><b>Main-Phase</b><br>'
                    f'<span style="color:{mp_col_tb};font-size:20px;font-weight:bold;">{mp["intensity_dst"]:+.0f} nT</span> '
                    f'<span style="color:#8b949e;font-size:12px;">({mp_lbl_tb})</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="storm-info-card"><b>Main-Phase</b><br>'
                    '<span style="color:#6b7280;">No active storm</span></div>',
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
                    f'~Kp {kp_med:.1f} <span style="color:#6b7280;">({kp_p10:.1f}–{kp_p90:.1f})</span></div>'
                    f'<div style="font-size:10px;color:#6b7280;margin-top:3px;">'
                    f'P(storm, Dst ≤ {STORM_THRESHOLD:.0f} nT): {prob:.0f}%</div>',
                    unsafe_allow_html=True,
                )

        # ── Model A early warning forecast ────────────────────────────────────────
        # Shows both: the Dst forecast (pred_early) as the headline metric like Model B's
        # cards, and P(storm) (prob_early -- the actually-validated output, AUC 0.90/0.84/0.73)
        # as a small de-emphasized line underneath. pred_early's own regression R² is weak
        # (negative at +24h -- docs/ROADMAP.md Tier 1.3), so it's shown softer/smaller, matching
        # how it's already caveated in the sidebar toggle's help text.
        if prob_early is not None:
            st.subheader('Early Warning — Model A  (+6h / +12h / +24h)')
            e1, e2, e3 = st.columns(3)
            for col, h, p in zip([e1, e2, e3], HORIZONS_A, prob_early):
                dst_val = pred_early[HORIZONS_A.index(h)] if pred_early is not None else None
                if dst_val is not None:
                    label, color = storm_label(dst_val)
                else:
                    label = 'Storm likely' if p >= 0.5 else 'Quiet likely'
                    color = '#f87171' if p >= 0.5 else '#4ade80'
                with col:
                    if dst_val is not None:
                        st.metric(f'+{h}h', f'{dst_val:+.0f} nT')
                    else:
                        st.metric(f'+{h}h', f'{p*100:.0f}%')
                    st.markdown(
                        f'<div class="storm-badge" style="background:{color}22;color:{color};'
                        f'border:1px solid {color};opacity:0.85">{label}</div>'
                        f'<div style="font-size:10px;color:#6b7280;margin-top:3px;">'
                        f'P(storm, Dst ≤ {model_a_threshold:.0f} nT): {p*100:.0f}%</div>',
                        unsafe_allow_html=True,
                    )

            # +6h agreement check — compare Model A's P(storm) against Model B's storm_probability
            # at the matching horizon (both are now probabilities, not a Dst-nT difference).
            b_prob_6h = float(prob_dst[HORIZONS.index(6)]) if 6 in HORIZONS else None
            a_prob_6h = float(prob_early[0]) * 100
            if b_prob_6h is not None:
                prob_diff = abs(a_prob_6h - b_prob_6h)
                if prob_diff < 15:
                    st.success(f'+6h agreement: Model B {b_prob_6h:.0f}% vs Model A {a_prob_6h:.0f}% storm probability — high confidence ({prob_diff:.0f}pp diff)')
                elif prob_diff < 40:
                    st.warning(f'+6h divergence: Model B {b_prob_6h:.0f}% vs Model A {a_prob_6h:.0f}% storm probability — moderate uncertainty ({prob_diff:.0f}pp diff)')
                else:
                    st.error(f'+6h strong disagreement: Model B {b_prob_6h:.0f}% vs Model A {a_prob_6h:.0f}% storm probability — high uncertainty ({prob_diff:.0f}pp diff)')
                    # Empirically measured on 4,663 held-out disagreement cases (2017–2026):
                    # Model B is correct in 81.7% of disagreements, and a solo Model A alarm
                    # verifies only 16.6% of the time — see docs/MODEL_AB_DISAGREEMENT.md.
                    leaning = 'Model B' if b_prob_6h >= a_prob_6h else 'Model B (its quiet call), treating Model A\'s alarm as an early flag to watch rather than a confirmed storm'
                    st.caption(
                        f'Historical resolution of A/B disagreements (4,663 held-out cases, 2017–2026): '
                        f'Model B was right 81.7% of the time; a solo Model A alarm verified only 16.6% '
                        f'of the time. Lean toward {leaning}.'
                    )

        st.divider()

        st.subheader('Solar Wind & Forecast Charts')
        st.plotly_chart(chart_dst(df_display, pred_dst, now_time, ACCURACY_ACTIVE, track_df), width='stretch')

        col_l, col_r = st.columns(2)
        with col_l:
            st.plotly_chart(chart_bz(df_display), width='stretch')
            st.plotly_chart(chart_speed(df_display), width='stretch')
        with col_r:
            st.plotly_chart(chart_vbs(df_display), width='stretch')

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
        return {'df': df, 'pred_dst': pred_dst}
    _live_result = _render_live_body() or {}
    live_df = _live_result.get('df')
    live_pred_dst = _live_result.get('pred_dst')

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

    def _render_replay_body():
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
            return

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
            return

        if len(storm_display) == 0:
            st.error(
                'No data returned for this storm window. '
                'For the June 2026 storm, NASA SPDF may not have published the data yet '
                '(typical lag: 1-3 months). Try again later or select a different storm.'
            )
            return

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
        st.plotly_chart(chart_replay_dst(storm_display, pred_df, step), width='stretch')

        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            st.plotly_chart(chart_replay_bz(storm_display, step),    width='stretch')
        with rc2:
            st.plotly_chart(chart_replay_speed(storm_display, step), width='stretch')
        with rc3:
            st.plotly_chart(chart_replay_vbs(storm_display, step),   width='stretch')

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

        # Animation loop — uses st_autorefresh (schedules a future rerun) rather than
        # time.sleep()+st.rerun() (which aborts script execution immediately, so any
        # tab defined later in this file — CME Watch, Archive — would never render
        # for as long as playback was active, since st.rerun() never returns).
        if st.session_state.replay_playing:
            delay_ms = int(st.session_state.get('replay_speed_delay', 0.3) * 1000)
            st_autorefresh(interval=delay_ms, key='replay_autorefresh')
            new_step = st.session_state.replay_step + 1
            if new_step > max_step:
                st.session_state.replay_playing = False
            else:
                st.session_state.replay_step = new_step
    _render_replay_body()

# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — CME WATCH (every currently-tracked CME, not just the top banner pick)
# ════════════════════════════════════════════════════════════════════════════════
with tab_cme_watch:
    try:
        st.markdown('#### 🛰️ All Currently Tracked CMEs')
        st.caption(
            f'Every halo/partial-halo CME detected in the last {CME_CANDIDATE_DAYS} days whose predicted arrival '
            'window hasn\'t passed yet — not just the single highest-probability one shown in the banner. '
            'Sorted by soonest predicted arrival.'
        )
        watch_now = pd.Timestamp.now(tz='UTC')
        with st.spinner('Fetching live CME catalog (CACTus)...'):
            pending_cmes, _ = compute_cme_watchlist(watch_now, use_xray=USE_XRAY_CME)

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
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
            st.caption(
                'Based on automated real-time CME detection (CACTus) — coarser than the offline-validated '
                f'numbers; treat as directional, not precise. {"Includes" if USE_XRAY_CME else "Excludes"} X-ray '
                'flare data. Once a CME\'s predicted arrival window passes, it moves to the Archive tab.'
            )
    except Exception as e:
        st.exception(e)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — ARCHIVE (storms that have resolved)
# ════════════════════════════════════════════════════════════════════════════════
with tab_archive:
    try:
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
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
        st.caption(
            'These are the model\'s original predictions at time of archiving, not verified against what actually '
            'happened — cross-check against the Storm Replay tab or records/ logs for ground truth.'
        )
    except Exception as e:
        st.exception(e)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 5 — ALTITUDE IMPACT
# ════════════════════════════════════════════════════════════════════════════════
with tab_altitude:
    try:
        st.markdown('#### 🌐 Altitude Impact')
        st.caption(
            'Where in near-Earth space the current/forecast storm level actually matters, and why. '
            'The LEO drag numbers are a real physics calculation; the other bands are reference '
            'domain knowledge, not model output — the two are kept visually separate below.'
        )

        alt_table = load_altitude_table()
        if alt_table is None:
            st.info('Altitude impact table not found (data/altitude_impact_table.json missing).')
        else:
            # Use the current live Kp if available, else fall back to the +6h forecast's
            # expected Kp band — either way this is a real number, not a placeholder.
            kp_now = None
            if live_df is not None:
                try:
                    kp_now = float(live_df['Kp'].iloc[-1])
                except Exception:
                    pass
            if kp_now is None and live_pred_dst is not None:
                try:
                    horizon_dst = float(live_pred_dst[HORIZONS.index(6)]) if 6 in HORIZONS else float(live_pred_dst[-1])
                    kp_now, _, _ = expected_kp(horizon_dst)
                except Exception:
                    pass

            if kp_now is None:
                st.warning('No current Kp available to drive the altitude calculation.')
            else:
                st.markdown(f'**Driving Kp: {kp_now:.1f}** (from live NOAA feed)')
                ratios = leo_drag_ratios(kp_now, alt_table)

                col1, col2 = st.columns([3, 2])
                with col1:
                    st.markdown('##### LEO Satellite Drag — real physics (NRLMSIS)')
                    fig = go.Figure()
                    alts = sorted(ratios.keys())
                    fig.add_trace(go.Bar(
                        x=[f'{a} km' for a in alts], y=[ratios[a] for a in alts],
                        marker_color='#028090',
                        text=[f'{ratios[a]:.2f}×' for a in alts], textposition='outside',
                    ))
                    fig.add_hline(y=1.0, line_dash='dash', line_color='#6b7280',
                                  annotation_text='Kp=1 quiet baseline')
                    fig.update_layout(
                        yaxis_title='Density ratio vs. quiet (∝ drag increase)',
                        template='plotly_dark', height=380, margin=dict(t=20, b=20),
                    )
                    st.plotly_chart(fig, width='stretch')
                    st.caption(
                        'Density ratio peaks around 800–1200 km at high Kp — matches known '
                        'thermosphere-heating physics (the mechanism behind the Feb 2022 Starlink '
                        'de-orbit event, where ~40 satellites were lost to storm-driven drag).'
                    )
                with col2:
                    st.markdown('##### Reference — other altitude bands')
                    for band in ALTITUDE_BANDS_QUALITATIVE:
                        st.markdown(
                            f'<div class="storm-info-card"><b>{band["band"]}</b><br>'
                            f'<span style="font-size:12px;color:#8b949e;">{band["mechanism"]}</span></div>',
                            unsafe_allow_html=True,
                        )
    except Exception as e:
        st.exception(e)

# ════════════════════════════════════════════════════════════════════════════════
# TAB 6 — ABOUT / METHODOLOGY
# ════════════════════════════════════════════════════════════════════════════════
with tab_about:
    try:
        st.markdown('#### ℹ️ About This System')
        st.caption(
            'What each model actually does, how it was trained, and its honest, tested limitations — '
            'the same rigor documented in this project\'s technical reports, made visible in the app itself.'
        )

        with st.expander('🔴 Model B — Short-Term Dst Forecaster (+1h / +3h / +6h)', expanded=True):
            st.markdown(
                '4 trained variants (LSTM, Stratified Ensemble, Weighted Ensemble, Stratified+Weighted '
                'Ensemble), 17 features, 24h lookback. Held-out test MAE ranges 2.6–8.0 nT depending on '
                'variant and horizon. Weighted Ensemble is the best all-around performer, though the '
                'margin narrows on real extreme storms (see the 25-storm backtest report).'
            )
        with st.expander('🟣 Model A — Early Warning Classifier (+6h / +12h / +24h)'):
            st.markdown(
                'LSTM classifier, 14 features, deliberately excludes Dst/Kp for genuine early warning. '
                'AUC 0.897 / 0.837 / 0.730 at +6h/+12h/+24h. A secondary regression variant also runs, '
                'shown de-emphasized (its own R² is weaker: 0.534 / 0.369 / 0.179).'
            )
        with st.expander('🛰️ CME Outlook Model'):
            st.markdown(
                '3 × GradientBoosting (classifier + arrival + severity), trained on 3,791 halo/partial-halo '
                'LASCO CME events. AUC ~0.61 — a real but honest ceiling: neither LASCO nor CACTus captures '
                'the CME\'s internal magnetic orientation, the dominant driver of whether a storm actually happens.'
            )
        with st.expander('🌩️ Main-Phase Intensity & Duration Model'):
            st.markdown(
                '2-stage stratified GradientBoosting (severity classifier -> specialist regressors). '
                'Intensity MAE 10.4 nT, duration MAE 5.1h overall — but rare severe/extreme storms '
                '(n=6 in test) have much wider, explicitly flagged low-confidence intervals.'
            )
        with st.expander('♻️ Recovery-Phase Model'):
            st.markdown('Single GradientBoostingRegressor. Recovery-duration MAE 8.5h vs. 16.3h naive baseline.')

        st.markdown('##### Known limitations')
        st.markdown(
            '- Rare-event sample sizes are small (n=6–27 for severe/extreme storms) — confidence intervals '
            'for these groups are explicitly flagged low-confidence, not trusted at face value.\n'
            '- The CME model\'s ~0.61 AUC ceiling is a data limitation (no magnetic-orientation measurement '
            'exists in the source catalogs), not something more training data would fix.\n'
            '- Pre-1963 storms cannot be used for Main-Phase training — solar wind/IMF measurements simply '
            'don\'t exist before the satellite era, confirmed as a hard data wall.\n'
            '- Several candidate features were tested and rejected after real ablation testing (calibration, '
            'recurrence features, global TEC, extended windows) — see project documentation for full results.'
        )
        st.caption(
            'Full technical write-ups in the project repository: docs/MODELS_REFERENCE.md, '
            'docs/BACKTEST_25_STORMS.md, docs/MODEL_AB_DISAGREEMENT.md, docs/ROADMAP.md.'
        )

        # ── Running production accuracy (Roadmap 3.8 validation harness) ──────────
        # Distinct from the offline test-set numbers above: this is scored against
        # real archived predictions as storms actually resolve, updated by running
        # validate_predictions.py -- not a substitute for the offline numbers, a
        # running check that production behaves consistently with them over time.
        st.markdown('##### Running production accuracy')
        val_path = DATA / 'validation_report.json'
        if val_path.exists():
            with open(val_path) as f:
                val_report = json.load(f)
            sr = val_report.get('storms')
            if sr:
                st.markdown(
                    f'Scored against **{sr["n"]} archived storms** as of '
                    f'{val_report["generated_at"][:10]}: intensity MAE '
                    f'**{sr["intensity_mae_nt"]} nT**, peak-time MAE '
                    f'**{sr["peak_time_mae_h"]}h**.'
                )
                if sr['n'] < 20:
                    st.caption(
                        f'Small sample (n={sr["n"]}) — treat as a running check, not yet a '
                        'statistically reliable production accuracy estimate. Grows automatically '
                        'as more storms resolve.'
                    )
            else:
                st.caption('No archived storms scored yet — populates automatically as storms resolve.')
        else:
            st.caption('Validation report not yet generated — run `validate_predictions.py`.')
    except Exception as e:
        st.exception(e)
