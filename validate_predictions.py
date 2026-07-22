"""
Continuous validation harness (Roadmap 3.8) — headless, no Streamlit.

Scores every archived prediction (data/archive.json) against the real outcome
that was recorded at archiving time, and writes a running-accuracy summary to
data/validation_report.json. Intended to run on a schedule (e.g. nightly via
cron/GitHub Actions), independent of the live app.

Storms: archive_resolved_events() in predictor_core.py already stores both the
model's onset-time prediction (predicted_intensity_dst, predicted_peak_time)
and the observed outcome (intensity_dst, peak_time, duration_h) at archiving
time -- so no new data fetch is needed to score these.

CMEs: archived CME entries only store the model's prediction (probability,
arrival_time, severity_dst) -- there is no stored ground truth for "did this
CME actually cause a storm". Cross-referencing against real Dst around each
predicted arrival window would need a live NOAA/OMNI2 fetch; left as a
documented gap here rather than silently skipped, since the sample size
(2 archived CME events as of this writing) is currently too small for that
cross-reference to be meaningful anyway -- matches the same "don't claim more
than the data supports" discipline as the rest of this project's ablations.

Usage:
    python validate_predictions.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from predictor_core import DATA, load_archive

REPORT_PATH = DATA / 'validation_report.json'


def score_storms(storms):
    if not storms:
        return None
    intensity_err = np.array([abs(s['intensity_dst'] - s['predicted_intensity_dst']) for s in storms])
    peak_time_err_h = []
    for s in storms:
        try:
            actual_peak = pd.Timestamp(s['peak_time'])
            pred_peak = pd.Timestamp(s['predicted_peak_time'])
            peak_time_err_h.append(abs((actual_peak - pred_peak).total_seconds()) / 3600)
        except Exception:
            continue
    return {
        'n': len(storms),
        'intensity_mae_nt': round(float(intensity_err.mean()), 2),
        'intensity_mae_std_nt': round(float(intensity_err.std()), 2) if len(intensity_err) > 1 else None,
        'peak_time_mae_h': round(float(np.mean(peak_time_err_h)), 2) if peak_time_err_h else None,
        'worst_miss_nt': round(float(intensity_err.max()), 2),
        'best_hit_nt': round(float(intensity_err.min()), 2),
    }


def score_cmes(cmes):
    if not cmes:
        return None
    return {
        'n': len(cmes),
        'note': (
            'Archived CME entries store only the prediction, not a confirmed observed outcome -- '
            'cross-referencing against real Dst at each predicted arrival window is a documented gap, '
            'not silently skipped. Sample size is also currently too small (n<10) for a meaningful check.'
        ),
        'mean_predicted_probability': round(float(np.mean([c['probability'] for c in cmes])), 3),
        'mean_predicted_severity_dst': round(float(np.mean([c['severity_dst'] for c in cmes])), 1),
    }


def main():
    archive = load_archive()
    storms_report = score_storms(archive.get('storms', []))
    cmes_report = score_cmes(archive.get('cmes', []))

    report = {
        'generated_at': pd.Timestamp.now(tz='UTC').isoformat(),
        'storms': storms_report,
        'cmes': cmes_report,
    }
    with open(REPORT_PATH, 'w') as f:
        json.dump(report, f, indent=2)

    print(f'Validation report written to {REPORT_PATH}')
    if storms_report:
        print(f"Storms (n={storms_report['n']}): intensity MAE {storms_report['intensity_mae_nt']} nT, "
              f"peak-time MAE {storms_report['peak_time_mae_h']}h")
    else:
        print('No archived storms to score yet.')
    if cmes_report:
        print(f"CMEs (n={cmes_report['n']}): prediction summary only (see note in report) — "
              f"no observed-outcome cross-reference yet.")
    else:
        print('No archived CMEs to score yet.')


if __name__ == '__main__':
    main()
