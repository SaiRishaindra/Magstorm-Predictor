"""
generate_storm_video.py
=======================
Creates an MP4 animation of Dst (actual vs LSTM forecast) for each historical
storm and saves them to results/.

Run on Colab:
    !python generate_storm_video.py

Run locally:
    python generate_storm_video.py

Requirements: ffmpeg must be available.
On Colab:  !apt-get install -y ffmpeg
On local:  install via https://ffmpeg.org/download.html
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.lines import Line2D
from pathlib import Path
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA    = Path('data')
RESULTS = Path('results')
RESULTS.mkdir(exist_ok=True)

# ── Constants (must match training) ───────────────────────────────────────────
FEATURE_COLS = [
    'Bz', 'Bt', 'By', 'speed', 'density', 'pressure',
    'Bz_neg', 'VBs', 'dp_dt', 'dDst_dt',
    'hour_sin', 'hour_cos',
    'Bz_3h', 'VBs_6h', 'speed_3h',
    'Dst', 'Kp',
]
LOOKBACK = 24
HORIZONS = [1, 3, 6]
DEVICE   = 'cuda' if torch.cuda.is_available() else 'cpu'

# Storm → CSV mapping (must match app.py safe_name logic)
STORMS = {
    'May 2024 — Carrington-class (Dst ≈ −412 nT)': {
        'csv': 'May_2024___Carrington_class__Dst____412.csv',
        'peak': '2024-05-11',
    },
    'Halloween 2003 (Dst ≈ −353 nT)': {
        'csv': 'Halloween_2003__Dst____353_nT.csv',
        'peak': '2003-10-30',
    },
    "St. Patrick's Day 2015 (Dst ≈ −222 nT)": {
        'csv': None,   # will skip if CSV missing
        'peak': '2015-03-17',
    },
    'September 2017 (Dst ≈ −142 nT)': {
        'csv': 'September_2017__Dst____142_nT.csv',
        'peak': '2017-09-08',
    },
}

OMNI_COLS = {
    'year': 0, 'doy': 1, 'hour': 2,
    'Bt': 9, 'By': 12, 'Bz': 13,
    'speed': 24, 'density': 26, 'pressure': 28,
    'Dst': 40, 'Kp': 41,
}
OMNI_FILL = {
    'Bz': 999.9, 'Bt': 999.9, 'By': 999.9,
    'speed': 9999.0, 'density': 999.9, 'pressure': 99.99,
    'Dst': 99999.0, 'Kp': 999.0,
}

# ── Video settings ─────────────────────────────────────────────────────────────
FPS        = 24          # frames per second in output video
HOURS_PER_FRAME = 1      # each frame advances this many hours
DPI        = 150
FIGSIZE    = (14, 6)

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


QUIET_THRESHOLD    = -50
MODERATE_THRESHOLD = -100


class StratifiedEnsemble:
    REGIMES = ['quiet', 'moderate', 'intense']

    def __init__(self, input_size, device='cpu'):
        self.device = device
        self.models = {r: StormLSTM(input_size).to(device) for r in self.REGIMES}

    def get_regime(self, dst_val):
        if dst_val <= MODERATE_THRESHOLD: return 'intense'
        if dst_val <= QUIET_THRESHOLD:    return 'moderate'
        return 'quiet'

    def forward(self, x, current_dst):
        m = self.models[self.get_regime(current_dst)]
        m.eval()
        with torch.no_grad():
            return m(x)

    def eval(self):
        for m in self.models.values(): m.eval()
        return self

    def load_state_dicts(self, states):
        for r, sd in states.items(): self.models[r].load_state_dict(sd)


def load_model(model_type='original'):
    if model_type == 'ensemble':
        ckpt = torch.load(DATA / 'ensemble_model.pt', map_location=DEVICE, weights_only=False)
        m = StratifiedEnsemble(input_size=len(FEATURE_COLS), device=DEVICE)
        m.load_state_dicts(ckpt['model_states'])
        m.eval()
        return m, ckpt['scaler_X'], ckpt['scaler_y'], 'ensemble'
    else:
        ckpt = torch.load(DATA / 'storm_model.pt', map_location=DEVICE, weights_only=False)
        m = StormLSTM(input_size=len(FEATURE_COLS), n_outputs=len(HORIZONS)).to(DEVICE)
        m.load_state_dict(ckpt['model_state'])
        m.eval()
        return m, ckpt['scaler_X'], ckpt['scaler_y'], 'original'


# ── Feature engineering ────────────────────────────────────────────────────────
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


# ── Load storm data ────────────────────────────────────────────────────────────
def load_storm_csv(csv_name):
    path = DATA / 'storms' / csv_name
    df = pd.read_csv(path, index_col='time', parse_dates=True)
    if df.index.tzinfo is None:
        df.index = df.index.tz_localize('UTC')
    return df


def load_storm_omni(start, end, peak):
    """Load directly from OMNI2 if CSV cache doesn't exist."""
    omni_path = DATA / 'omni2_all_years.dat.txt'
    if not omni_path.exists():
        return None

    start_load = pd.Timestamp(start, tz='UTC') - pd.Timedelta(hours=LOOKBACK + 6)
    end_load   = pd.Timestamp(end,   tz='UTC') + pd.Timedelta(hours=6)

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
        pd.to_datetime(df['year'].astype(str) + df['doy'].astype(str).str.zfill(3), format='%Y%j')
        + pd.to_timedelta(df['hour'], unit='h')
    ).dt.tz_localize('UTC')
    df = df.set_index('time').drop(columns=['year', 'doy', 'hour'])
    df = df[(df.index >= start_load) & (df.index <= end_load)]

    for col, fv in OMNI_FILL.items():
        df.loc[df[col] >= fv * 0.99, col] = np.nan

    df['Kp']      = df['Kp'].clip(0, 90) / 10
    df['Bz']      = df['Bz'].clip(-150, 150)
    df['Bt']      = df['Bt'].clip(0, 150)
    df['By']      = df['By'].clip(-150, 150)
    df['speed']   = df['speed'].clip(200, 2000)
    df['density'] = df['density'].clip(0, 200)
    df['pressure']= df['pressure'].clip(0, 100)
    df['Dst']     = df['Dst'].clip(-600, 100)
    df = df.ffill(limit=6).bfill(limit=2)
    return engineer_features(df)


# ── Batch predictions ──────────────────────────────────────────────────────────
def compute_predictions(storm_df, model, scaler_X, scaler_y, model_type='original'):
    records = []
    for i in range(LOOKBACK, len(storm_df)):
        window = storm_df[FEATURE_COLS].iloc[i - LOOKBACK:i].values
        if np.any(np.isnan(window)):
            records.append([np.nan, np.nan, np.nan])
            continue
        X   = scaler_X.transform(window)
        X_t = torch.FloatTensor(X).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            if model_type == 'ensemble':
                current_dst = float(storm_df['Dst'].iloc[i])
                out = model.forward(X_t, current_dst).cpu().numpy()
            else:
                out = model(X_t).cpu().numpy()
        pred = scaler_y.inverse_transform(out)[0]
        records.append(pred.tolist())

    display = storm_df.iloc[LOOKBACK:].copy()
    pred_df = pd.DataFrame(records, index=display.index,
                           columns=['pred_1h', 'pred_3h', 'pred_6h'])
    return display, pred_df


# ── Styling ────────────────────────────────────────────────────────────────────
BG      = '#0d1117'
PANEL   = '#161b22'
GRID    = '#2a2d35'
C_ACT   = '#4fc3f7'   # actual Dst — blue
C_1H    = '#fbbf24'   # +1h — amber
C_3H    = '#f97316'   # +3h — orange
C_6H    = '#ef4444'   # +6h — red
C_GT    = '#4ade80'   # ground truth markers — green

def storm_color(dst):
    if dst > -50:  return '#4ade80'
    if dst > -100: return '#fbbf24'
    if dst > -200: return '#f87171'
    return '#ef4444'


# ── Make video for one storm ───────────────────────────────────────────────────
def make_storm_video(storm_name, storm_info, model, scaler_X, scaler_y, model_type='original'):
    print(f'\n{"="*60}')
    print(f'Storm: {storm_name}')

    # Load data
    csv_name = storm_info.get('csv')
    if csv_name and (DATA / 'storms' / csv_name).exists():
        storm_df = load_storm_csv(csv_name)
        print(f'  Loaded from CSV cache.')
    else:
        print(f'  CSV cache missing — loading from OMNI2...')
        storm_df = load_storm_omni(
            storm_info.get('start', storm_info['peak']),
            storm_info.get('end',   storm_info['peak']),
            storm_info['peak'],
        )
        if storm_df is None:
            print(f'  Skipping — OMNI2 file not found.')
            return

    print(f'  {len(storm_df)} hours of data. Computing predictions...')
    display, pred_df = compute_predictions(storm_df, model, scaler_X, scaler_y, model_type)
    n = len(display)
    print(f'  {n} prediction frames. Building video...')

    model_type = getattr(model, '_model_type', 'original')
    times   = display.index
    actual  = display['Dst'].values
    p1h     = pred_df['pred_1h'].values
    p3h     = pred_df['pred_3h'].values
    p6h     = pred_df['pred_6h'].values
    t_float = np.arange(n)   # numeric x-axis

    # y-axis range
    all_vals = np.concatenate([actual, p1h, p3h, p6h])
    ymin = float(np.nanmin(all_vals)) * 1.15
    ymax = 30.0

    # ── Figure setup ──────────────────────────────────────────────────────────
    plt.rcParams.update({'text.color': 'white'})
    fig, ax = plt.subplots(figsize=FIGSIZE, facecolor=BG)
    ax.set_facecolor(PANEL)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID)
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.7)

    # Threshold lines
    ax.axhline(-50,  color='#f59e0b', linewidth=0.8, linestyle='--', alpha=0.6, label='Moderate (-50 nT)')
    ax.axhline(-100, color='#ef4444', linewidth=0.8, linestyle='--', alpha=0.6, label='Intense (-100 nT)')
    ax.axhline(-200, color='#dc2626', linewidth=0.8, linestyle='--', alpha=0.6, label='Extreme (-200 nT)')

    # Full actual (faint reference)
    ax.plot(t_float, actual, color=C_ACT, linewidth=0.7, alpha=0.18)

    # Dynamic lines/elements (updated each frame)
    line_act,  = ax.plot([], [], color=C_ACT,  linewidth=2.5, label='Observed Dst')
    line_1h,   = ax.plot([], [], color=C_1H,   linewidth=1.5, linestyle='--', alpha=0.9, label='+1h Forecast')
    line_3h,   = ax.plot([], [], color=C_3H,   linewidth=1.5, linestyle='--', alpha=0.9, label='+3h Forecast')
    line_6h,   = ax.plot([], [], color=C_6H,   linewidth=1.5, linestyle='--', alpha=0.9, label='+6h Forecast')

    scat_gt = ax.scatter([], [], color=C_GT, s=60, zorder=5, label='Ground truth @ horizons')
    vline   = ax.axvline(0, color='white', linewidth=1.2, linestyle=':', alpha=0.8)

    time_text = ax.text(0.01, 0.97, '', transform=ax.transAxes,
                        color='white', fontsize=10, va='top',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='#1c2128', alpha=0.8))
    dst_text  = ax.text(0.99, 0.97, '', transform=ax.transAxes,
                        color='white', fontsize=11, va='top', ha='right', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='#1c2128', alpha=0.8))

    # Legend and labels
    ax.set_xlim(-1, n)
    ax.set_ylim(ymin, ymax)

    # x-tick labels: show date every ~24 frames
    tick_step = max(1, n // 10)
    tick_pos  = list(range(0, n, tick_step))
    tick_lbl  = [times[i].strftime('%b %d') for i in tick_pos]
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_lbl, rotation=30, ha='right', fontsize=8, color='white')
    ax.set_ylabel('Dst (nT)', color='white')
    model_label = 'Stratified Ensemble' if model_type == 'ensemble' else 'LSTM'
    ax.set_title(f'{storm_name}\n{model_label} Forecast vs Observed Dst', color='white', fontsize=12, pad=10)

    legend = ax.legend(loc='lower left', framealpha=0.7, facecolor='#1c2128',
                       labelcolor='white', fontsize=8)

    plt.tight_layout()

    # ── Animation update ──────────────────────────────────────────────────────
    def update(frame):
        i = frame  # current cursor position

        # Observed trace up to cursor
        line_act.set_data(t_float[:i+1], actual[:i+1])

        # Forecast trails (last 12 hours of forecasts so you can see the trend)
        trail_start = max(0, i - 12)
        xs_trail = t_float[trail_start:i+1]

        p1 = [p1h[j] if not np.isnan(p1h[j]) else np.nan for j in range(trail_start, i+1)]
        p3 = [p3h[j] if not np.isnan(p3h[j]) else np.nan for j in range(trail_start, i+1)]
        p6 = [p6h[j] if not np.isnan(p6h[j]) else np.nan for j in range(trail_start, i+1)]

        # Shift forecast trails to their future positions
        line_1h.set_data(xs_trail + 1, p1)
        line_3h.set_data(xs_trail + 3, p3)
        line_6h.set_data(xs_trail + 6, p6)

        # Ground truth diamonds at forecast horizons from cursor
        gt_x, gt_y = [], []
        for h in HORIZONS:
            fi = i + h
            if fi < n and not np.isnan(actual[fi]):
                gt_x.append(t_float[fi])
                gt_y.append(actual[fi])
        if gt_x:
            scat_gt.set_offsets(np.column_stack([gt_x, gt_y]))
        else:
            scat_gt.set_offsets(np.empty((0, 2)))

        # Cursor line
        vline.set_xdata([t_float[i], t_float[i]])

        # Text overlays
        cur_time = times[i].strftime('%Y-%m-%d %H:%M UTC')
        time_text.set_text(f'Hour {i+1}/{n}  ·  {cur_time}')

        dst_now = actual[i]
        if not np.isnan(dst_now):
            col = storm_color(dst_now)
            dst_text.set_text(f'Dst = {dst_now:+.0f} nT')
            dst_text.set_color(col)
        else:
            dst_text.set_text('')

        return (line_act, line_1h, line_3h, line_6h, scat_gt, vline, time_text, dst_text)

    frames = list(range(0, n, HOURS_PER_FRAME))
    ani = animation.FuncAnimation(
        fig, update, frames=frames,
        interval=1000 // FPS,
        blit=True,
    )

    safe = ''.join(c if c.isalnum() else '_' for c in storm_name)[:40].rstrip('_')
    suffix = f'_{model_type}' if model_type != 'original' else ''
    out_path = RESULTS / f'{safe}{suffix}.mp4'

    writer = animation.FFMpegWriter(fps=FPS, bitrate=2000,
                                    metadata={'title': storm_name})
    ani.save(str(out_path), writer=writer, dpi=DPI,
             savefig_kwargs={'facecolor': BG})
    plt.close(fig)
    print(f'  Saved → {out_path}  ({n} frames @ {FPS} fps = ~{n//FPS}s video)')


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['original', 'ensemble'], default='original',
                        help='Which model to use for predictions')
    args = parser.parse_args()

    print(f'Loading {args.model} model...')
    model, scaler_X, scaler_y, model_type = load_model(args.model)
    model._model_type = model_type
    print(f'Model loaded on {DEVICE}.')

    STORMS_FULL = {
        'May 2024 — Carrington-class (Dst ≈ −412 nT)': {
            'csv':   'May_2024___Carrington_class__Dst____412.csv',
            'start': '2024-05-08', 'end': '2024-05-14', 'peak': '2024-05-11',
        },
        'Halloween 2003 (Dst ≈ −353 nT)': {
            'csv':   'Halloween_2003__Dst____353_nT.csv',
            'start': '2003-10-27', 'end': '2003-11-02', 'peak': '2003-10-30',
        },
        "St. Patrick's Day 2015 (Dst ≈ −222 nT)": {
            'csv':   "St__Patrick_s_Day_2015__Dst____222_nT.csv",
            'start': '2015-03-15', 'end': '2015-03-20', 'peak': '2015-03-17',
        },
        'September 2017 (Dst ≈ −142 nT)': {
            'csv':   'September_2017__Dst____142_nT.csv',
            'start': '2017-09-05', 'end': '2017-09-11', 'peak': '2017-09-08',
        },
        'August 2018 — G3 Storm (Dst approx -174 nT)': {
            'csv':   None,
            'start': '2018-08-24', 'end': '2018-08-28', 'peak': '2018-08-26',
        },
        'August 2011 — G3 Storm (Dst approx -113 nT)': {
            'csv':   None,
            'start': '2011-08-04', 'end': '2011-08-08', 'peak': '2011-08-06',
        },
        'November 2017 — G3 Storm (Dst approx -123 nT)': {
            'csv':   None,
            'start': '2017-11-06', 'end': '2017-11-10', 'peak': '2017-11-08',
        },
    }

    for name, info in STORMS_FULL.items():
        try:
            make_storm_video(name, info, model, scaler_X, scaler_y, model_type)
        except Exception as e:
            print(f'  ERROR on {name}: {e}')

    print(f'\nAll done. Videos saved to {RESULTS.resolve()}/')
