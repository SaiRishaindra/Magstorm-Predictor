"""
Headless prediction runner — no Streamlit, no browser, no UI.

Runs the exact same pipeline app.py's Live Dashboard tab runs (fetch live NOAA
data -> run Model B -> run Model A -> CME outlook -> main-phase outlook),
inserts one summary row into the `storm_predictions` Supabase table, and
generates + uploads a forecast-vs-actual Dst chart image to Supabase Storage
so the static space-weather site can display both.

Requires predictor_core.py to exist alongside this file.

Usage:
    python predict_and_store.py

Environment variables required:
    SUPABASE_URL           — same project the space weather site points at
    SUPABASE_SERVICE_KEY   — service role key (NOT the public anon/publishable
                              key) — only this key should ever be allowed to
                              insert into storm_predictions or write to
                              Storage; the site's public key only has SELECT
                              via RLS policy and public read on the bucket.
"""
import io
import os
import sys
import traceback

import matplotlib
matplotlib.use('Agg')  # headless — no display available in CI
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from supabase import create_client

from predictor_core import (
    DATA, DEVICE, FEATURE_COLS, HORIZONS, STORM_THRESHOLD,
    fetch_live_data, compute_forecast_track,
    load_model, load_ensemble_model, load_weighted_ensemble,
    load_stratified_weighted_ensemble, load_model_a,
    run_prediction, run_ensemble_prediction, run_weighted_prediction,
    run_stratified_weighted_prediction, run_model_a_prediction,
    storm_probability, storm_label,
    compute_cme_outlook, compute_main_phase_outlook,
)

CHART_HOURS_SHOWN = 48
CHART_BUCKET = 'charts'
CHART_FILENAME = 'latest_dst_forecast.png'


def pick_best_model_b():
    """Mirrors app.py's sidebar preference order, just without a human picking:
    prefer the most sophisticated variant that actually has a trained artifact
    on disk, falling back down to the plain LSTM (which always exists)."""
    if (DATA / 'stratified_weighted_ensemble.pt').exists():
        model, scaler_X, scaler_y, acc = load_stratified_weighted_ensemble()
        return 'stratified_weighted_ensemble', run_stratified_weighted_prediction, model, scaler_X, scaler_y, acc
    if (DATA / 'weighted_ensemble.pt').exists():
        model, scaler_X, scaler_y, acc = load_weighted_ensemble()
        return 'weighted_ensemble', run_weighted_prediction, model, scaler_X, scaler_y, acc
    if (DATA / 'ensemble_model.pt').exists():
        model, scaler_X, scaler_y, acc = load_ensemble_model()
        return 'stratified_ensemble', run_ensemble_prediction, model, scaler_X, scaler_y, acc
    model, scaler_X, scaler_y, acc = load_model()
    return 'lstm', run_prediction, model, scaler_X, scaler_y, acc


def make_window_predict_fn(variant_name, model, scaler_X, scaler_y):
    """Adapts the model-specific run_*_prediction functions (which take a full
    df) into the (window_ndarray, current_dst) -> pred_array shape that
    compute_forecast_track's walk-forward backtest needs."""
    def fn(window, current_dst):
        X_t = torch.FloatTensor(scaler_X.transform(window)).unsqueeze(0).to(DEVICE)
        if variant_name == 'lstm':
            with torch.no_grad():
                pred_scaled = model(X_t).cpu().numpy()
        elif variant_name == 'stratified_ensemble':
            pred_scaled = model.predict(X_t, current_dst).cpu().numpy()
        elif variant_name == 'weighted_ensemble':
            pred_scaled = model.predict(X_t).reshape(1, -1)
        elif variant_name == 'stratified_weighted_ensemble':
            pred_scaled = model.predict(X_t, current_dst).reshape(1, -1)
        else:
            raise ValueError(f'Unknown variant: {variant_name}')
        return scaler_y.inverse_transform(pred_scaled)[0]
    return fn


def generate_forecast_chart(df, track_df, hours_shown=CHART_HOURS_SHOWN):
    """Observed Dst vs the model's own +1h forecast, shifted forward in time
    so both lines line up against what actually happened at that hour. Not a
    byte-for-byte port of app.py's Plotly chart_dst (that function's full body
    wasn't part of what was read from app.py) — this is a from-scratch
    matplotlib equivalent built for a static PNG rather than an interactive
    Streamlit chart."""
    cutoff = df.index[-1] - pd.Timedelta(hours=hours_shown)
    actual = df[df.index >= cutoff]['Dst']

    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=110)
    ax.plot(actual.index, actual.values, color='#003366', linewidth=1.6, label='Observed Dst')

    if track_df is not None and 'pred_1h' in track_df.columns and len(track_df):
        pred = track_df[track_df.index >= cutoff - pd.Timedelta(hours=1)]['pred_1h']
        if len(pred):
            shifted_index = pred.index + pd.Timedelta(hours=1)
            ax.plot(shifted_index, pred.values, color='#cc3300', linewidth=1.3,
                     linestyle='--', label='Forecast (+1h, made 1h ahead)')

    ax.axhline(0, color='#999999', linewidth=0.5)
    ax.set_ylabel('Dst (nT)')
    ax.set_title(f'Geomagnetic Storm Predictor — last {hours_shown}h', fontsize=10)
    ax.legend(loc='lower left', fontsize=8, frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %HUTC'))
    fig.autofmt_xdate(rotation=30)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def upload_chart(sb, png_bytes):
    """Best-effort — never break the whole run over a chart upload failure;
    the storm_predictions row is the important part."""
    try:
        sb.storage.from_(CHART_BUCKET).upload(
            CHART_FILENAME, png_bytes,
            {'content-type': 'image/png', 'upsert': 'true'},
        )
        return True
    except Exception:
        traceback.print_exc()
        return False


def build_summary_and_chart():
    df, meta = fetch_live_data()
    now_time = df.index[-1]

    variant_name, predict_fn, model, scaler_X, scaler_y, acc = pick_best_model_b()
    pred_dst = predict_fn(model, scaler_X, scaler_y, df)   # [+1h, +3h, +6h]

    worst_idx = int(np.argmin(pred_dst))
    worst_dst = float(pred_dst[worst_idx])
    worst_label, _ = storm_label(worst_dst)
    worst_prob = storm_probability(
        worst_dst, acc.get(f'+{HORIZONS[worst_idx]}h', {}).get('RMSE', 10.0)
    )

    # Model A — early warning, best-effort (skip entirely if artifact missing)
    early_6h, early_agree = None, None
    if (DATA / 'model_a.pt').exists():
        try:
            model_a, scaler_Xa, scaler_ya, _ = load_model_a()
            pred_a = run_model_a_prediction(model_a, scaler_Xa, scaler_ya, df)  # [+6h,+12h,+24h]
            early_6h = float(pred_a[0])
            b_6h = float(pred_dst[HORIZONS.index(6)])
            early_agree = (early_6h <= STORM_THRESHOLD) == (b_6h <= STORM_THRESHOLD)
        except Exception:
            early_6h, early_agree = None, None

    # CME outlook — base variant (matches app.py's sidebar default: X-ray toggle off)
    try:
        cme = compute_cme_outlook(now_time, use_xray=False)
    except Exception:
        cme = None
    cme_outlook_text = None
    if cme:
        co_label, _ = storm_label(cme['severity_dst'])
        cme_outlook_text = (
            f"CME detected {cme['cme_time'].strftime('%b %d, %H:%M UTC')} — "
            f"likely arrival {cme['arrival_time'].strftime('%b %d, %H:%M UTC')} "
            f"(±{cme['arrival_mae_h']:.0f}h), {cme['probability']*100:.0f}% chance of storm, "
            f"est. {cme['severity_dst']:+.0f} nT ({co_label})"
        )

    # Main-phase outlook — best-effort, same as app.py's try/except around this call
    try:
        mp = compute_main_phase_outlook(df)
    except Exception:
        mp = None
    main_phase_text = None
    if mp:
        state = 'recovering (observed)' if mp['resolved_from_data'] else 'in progress (predicted)'
        main_phase_text = (
            f"Main phase onset {mp['onset_time'].strftime('%b %d, %H:%M UTC')}, {state} — "
            f"{mp['group']} severity, intensity {mp['intensity_dst']:+.0f} nT, "
            f"duration ~{mp['duration_h']:.1f}h"
        )

    # Walk-forward backtest track (for the forecast-vs-actual chart). Cheap: a
    # few dozen small-model forward passes over the live window, not a big deal
    # to redo every 15 minutes.
    try:
        track_fn = make_window_predict_fn(variant_name, model, scaler_X, scaler_y)
        track_df = compute_forecast_track(df, track_fn)
    except Exception:
        traceback.print_exc()
        track_df = None

    chart_png = generate_forecast_chart(df, track_df)

    summary = {
        'dst_now':             float(df['Dst'].iloc[-1]),
        'bz_now':              float(df['Bz'].iloc[-1]),
        'speed_now':           float(df['speed'].iloc[-1]),
        'forecast_1h':         float(pred_dst[HORIZONS.index(1)]),
        'forecast_3h':         float(pred_dst[HORIZONS.index(3)]),
        'forecast_6h':         float(pred_dst[HORIZONS.index(6)]),
        'storm_probability':   round(worst_prob / 100.0, 4),   # store as 0-1, not 0-100
        'worst_severity':      worst_label,
        'model_variant':       variant_name,
        'early_warning_6h':    early_6h,
        'early_warning_agree': early_agree,
        'cme_outlook':         cme_outlook_text,
        'main_phase_status':   main_phase_text,
    }
    return summary, chart_png


def main():
    url = os.environ['SUPABASE_URL']
    key = os.environ['SUPABASE_SERVICE_KEY']
    sb = create_client(url, key)

    summary, chart_png = build_summary_and_chart()
    sb.table('storm_predictions').insert(summary).execute()
    print('Inserted storm_predictions row:', summary)

    uploaded = upload_chart(sb, chart_png)
    print('Chart uploaded.' if uploaded else 'Chart upload FAILED (see traceback above) — row was still inserted.')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        # Fail loudly in CI logs, but with a non-zero exit so the Actions run
        # shows red and you actually notice if something breaks.
        traceback.print_exc()
        sys.exit(1)
