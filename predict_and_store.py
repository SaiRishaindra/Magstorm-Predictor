"""
Headless prediction runner — no Streamlit, no browser, no UI.

Runs the exact same pipeline app.py's Live Dashboard tab runs (fetch live NOAA
data -> run Model B -> run Model A -> CME outlook -> main-phase outlook),
then inserts one summary row into the `storm_predictions` Supabase table so
the static space-weather site can read the latest prediction.

Requires predictor_core.py to exist alongside this file (see REFACTOR_STEPS.md
for how to create it out of app.py — it's a cut/paste, not a rewrite).

Usage:
    python predict_and_store.py

Environment variables required:
    SUPABASE_URL           — same project the space weather site points at
    SUPABASE_SERVICE_KEY   — service role key (NOT the public anon/publishable
                              key) — only this key should ever be allowed to
                              insert into storm_predictions; the site's public
                              key should only have SELECT via RLS policy.
"""
import os
import sys
import traceback

import numpy as np
from supabase import create_client

from predictor_core import (
    DATA, HORIZONS, STORM_THRESHOLD,
    fetch_live_data,
    load_model, load_ensemble_model, load_weighted_ensemble,
    load_stratified_weighted_ensemble, load_model_a,
    run_prediction, run_ensemble_prediction, run_weighted_prediction,
    run_stratified_weighted_prediction, run_model_a_prediction,
    storm_probability, storm_label,
    compute_cme_outlook, compute_main_phase_outlook,
)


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


def build_summary():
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

    return {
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


def main():
    url = os.environ['SUPABASE_URL']
    key = os.environ['SUPABASE_SERVICE_KEY']
    sb = create_client(url, key)

    summary = build_summary()
    sb.table('storm_predictions').insert(summary).execute()
    print('Inserted storm_predictions row:', summary)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        # Fail loudly in CI logs, but with a non-zero exit so the Actions run
        # shows red and you actually notice if something breaks.
        traceback.print_exc()
        sys.exit(1)
