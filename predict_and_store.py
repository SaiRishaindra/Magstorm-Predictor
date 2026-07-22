"""
Headless prediction runner — no Streamlit, no browser, no UI.

Runs the exact same pipeline app.py's Live Dashboard tab runs (fetch live NOAA
data -> run Model B -> run Model A -> CME outlook -> main-phase outlook),
inserts one summary row into the `storm_predictions` Supabase table, and
generates + uploads the same Dst forecast-vs-actual chart app.py's Live
Dashboard shows (chart_dst, lines 1451-1508) to Supabase Storage as a static
PNG, so the static space-weather site can display it.

Requires predictor_core.py to exist alongside this file.

Static PNG export needs the `kaleido` package (plotly's headless renderer) —
add it to requirements.txt: `pip install kaleido`.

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
import os
import sys
import traceback

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import torch
from supabase import create_client

from predictor_core import (
    DATA, DEVICE, FEATURE_COLS, HORIZONS, HORIZONS_A, STORM_THRESHOLD,
    fetch_live_data, compute_forecast_track,
    load_model, load_ensemble_model, load_weighted_ensemble,
    load_stratified_weighted_ensemble, load_model_a_classifier,
    run_prediction, run_ensemble_prediction, run_weighted_prediction,
    run_stratified_weighted_prediction, run_model_a_classifier_prediction,
    storm_probability, storm_label,
    compute_cme_outlook, compute_main_phase_outlook,
    check_alert_thresholds, send_alert,
)

CHART_BUCKET = 'charts'
CHART_FILENAME = 'latest_dst_forecast.png'

# ── Verbatim from app.py (lines 1431-1449): chart theme + per-horizon colors ──
DARK_BG  = '#0d1117'
PANEL_BG = '#161b22'
GRID_COL = '#2a2d35'
_TRACK_COLORS = {1: '#fbbf24', 3: '#fb923c', 6: '#f87171'}


def make_layout(title, ytitle, xtitle='UTC Time', height=280):
    """Verbatim from app.py (line 1435)."""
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


def chart_dst(df, pred_dst, now_time, accuracy, track_df=None):
    """Verbatim port of app.py's chart_dst (lines 1451-1508) — same traces,
    same colors, same layout. Only difference: this returns a `go.Figure`
    meant for `fig.write_image(...)` (static PNG) rather than
    `st.plotly_chart(fig)` (interactive, in-browser)."""
    # kaleido's static-PNG export uses a stricter JSON serializer (orjson) than
    # the browser renderer — it chokes on pd.Timestamp / DatetimeIndex objects
    # reaching the figure spec at all. Safest fix: convert every x-axis value
    # to a plain ISO-format string before it's ever attached to a trace/shape;
    # Plotly parses ISO strings back into dates fine for a date-type axis.
    def iso(ts):
        return pd.Timestamp(ts).isoformat()

    forecast_times = [iso(now_time + pd.Timedelta(hours=h)) for h in HORIZONS]

    # ±1 RMSE confidence band (RMSE is a good proxy for ±1σ prediction spread)
    rmse_vals = [accuracy[f'+{h}h']['RMSE'] for h in HORIZONS]
    upper = [float(p) + r for p, r in zip(pred_dst, rmse_vals)]
    lower = [float(p) - r for p, r in zip(pred_dst, rmse_vals)]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[iso(t) for t in df.index], y=df['Dst'], name='Observed Dst',
                             line=dict(color='#4fc3f7', width=2)))

    # Past forecasts — what the model predicted at each prior hour, plotted at
    # the time the prediction was *for*, so it lines up against Observed Dst.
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
                x=[iso(t) for t in target_times], y=track_df[col][mask],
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
    # add_vline() internally re-parses a date-axis x value into a pd.Timestamp
    # before storing it in the figure spec (a known plotly/kaleido interaction
    # issue), which reintroduces the same "Timestamp not JSON serializable"
    # error even though we passed a string. add_shape() doesn't do that
    # coercion, so use it directly for the same vertical "now" line instead.
    now_iso = iso(now_time)
    fig.add_shape(type='line', xref='x', yref='paper',
                  x0=now_iso, x1=now_iso, y0=0, y1=1,
                  line=dict(color='white', dash='dash', width=1))
    fig.update_layout(**make_layout('Dst Index — Observed & Forecast  (shaded = ±1σ)', 'Dst (nT)'))
    return fig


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

    # Model A — early warning classifier, best-effort (skip entirely if artifact missing).
    # Predicts P(storm, Dst <= model_a_threshold) per horizon -- not a Dst value (Tier 1.3
    # reframe: the earlier Dst-regression version had negative R^2 at +24h).
    early_6h_prob, early_agree, prob_a = None, None, None
    if (DATA / 'model_a_classifier.pt').exists():
        try:
            model_a, scaler_Xa, model_a_threshold, _ = load_model_a_classifier()
            prob_a = run_model_a_classifier_prediction(model_a, scaler_Xa, df)  # [+6h,+12h,+24h] probabilities
            early_6h_prob = float(prob_a[0])
            b_6h = float(pred_dst[HORIZONS.index(6)])
            early_agree = (early_6h_prob >= 0.5) == (b_6h <= STORM_THRESHOLD)
        except Exception:
            early_6h_prob, early_agree, prob_a = None, None, None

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

    # Walk-forward backtest track (for the "past forecast" dotted lines on the
    # chart). Cheap: a few dozen small-model forward passes over the live
    # window, not a big deal to redo every 15 minutes.
    try:
        track_fn = make_window_predict_fn(variant_name, model, scaler_X, scaler_y)
        track_df = compute_forecast_track(df, track_fn)
    except Exception:
        traceback.print_exc()
        track_df = None

    # Alert delivery (Roadmap Tier 4) — best-effort, never breaks the pipeline.
    # No-ops silently unless ALERT_WEBHOOK_URL is set (see predictor_core.send_alert).
    try:
        prob_dst_arr = [storm_probability(pred_dst[i], acc.get(f'+{h}h', {}).get('RMSE', 10.0))
                         for i, h in enumerate(HORIZONS)]
        triggered = check_alert_thresholds(
            prob_dst=prob_dst_arr, horizons_b=HORIZONS,
            prob_early=prob_a, horizons_a=HORIZONS_A,
            cme_outlook=cme, mp=mp,
        )
        for alert in triggered:
            sent = send_alert(alert)
            print(f"{'Sent' if sent else 'Would send (no ALERT_WEBHOOK_URL configured)'}: {alert['message']}")
    except Exception:
        traceback.print_exc()

    fig = chart_dst(df, pred_dst, now_time, accuracy=acc, track_df=track_df)
    # scale=2 -> effectively 2x resolution (960x560 base -> ~1920x1120), crisper
    # on high-DPI displays; kaleido renders this headlessly, no browser needed.
    chart_png = fig.to_image(format='png', width=960, height=400, scale=2)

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
        # BREAKING CHANGE (Tier 1.3 reframe): this field used to store a Dst value in nT
        # (e.g. -30.5). It now stores a 0-1 storm PROBABILITY, matching storm_probability's
        # convention. Any downstream consumer (the static site reading this Supabase table)
        # must be updated to treat this as a probability, not a physical Dst value.
        'early_warning_6h':    round(early_6h_prob, 4) if early_6h_prob is not None else None,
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
