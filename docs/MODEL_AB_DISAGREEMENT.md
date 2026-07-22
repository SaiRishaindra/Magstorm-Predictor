# Model A / Model B Disagreement Resolution

**Question:** when Model A's storm probability and Model B's Dst forecast disagree at +6h about
whether a storm is coming, which one should you trust?

## Method

Real held-out inference (not a guess): both models run on the same 24h sliding windows over the
chronological test period (2017-04 → 2026-05), stride-2 sampled for runtime, n=39,421 samples.
"Disagreement" = Model B forecasts Dst ≤ −30 nT (storm) while Model A's P(storm) < 50% (or vice
versa). "Correct" = matches the real observed Dst at +6h.

## Result

| | n | Rate |
|---|---|---|
| Agree | 34,758 | 88.2% |
| Disagree | 4,663 | 11.8% |

**On disagreement cases, Model B is correct 81.7% of the time vs. Model A's 18.3%.**

This isn't surprising — Model B has access to current Dst/Kp (strong autocorrelated signal for
the near-term target), while Model A deliberately excludes them for genuine early warning. B has
strictly more relevant information at the point of disagreement.

## The asymmetry that matters

| Disagreement type | n | Actual storm rate |
|---|---|---|
| B says storm, A says quiet | 970 | 75.5% |
| A says storm, B says quiet | 3,693 | 16.6% |

The two disagreement directions are not symmetric. When B raises an alarm A doesn't, B is usually
right (75.5%). But the far more common case — A raising an alarm B doesn't (3,693 vs 970) — is
usually a false alarm (only 16.6% actual storm rate). This matches Model A's documented low
precision (14.2%/10.9%/7.3% at +6h/+12h/+24h in `docs/MODELS_REFERENCE.md`): it's built to trade
precision for recall, so a solo Model A alert should be treated as "worth watching," not "storm
confirmed."

## Practical takeaway

- **When both agree:** high confidence either way (88.2% of the time).
- **When B says storm and A doesn't:** trust B (75.5% actual storm rate).
- **When A says storm and B doesn't:** treat as a low-confidence early flag, not a storm
  confirmation (16.6% actual storm rate) — this is Model A doing its job (catching storms B's
  Dst-dependent view can't see coming before Dst itself moves), not a bug, but the app's UI
  wording should not imply equal confidence to a Model B alert.

Reproduction: `analysis_model_ab_disagreement.py` in the repo root computes this directly from
`data/storm_model.pt` + `data/model_a_classifier.pt` against the real OMNI2 archive.
