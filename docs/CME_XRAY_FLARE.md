# GOES X-ray Flare Association — Design Notes ☀️

Why this was tried, how it works, and why it only helped a little. Companion to `docs/CME_OUTLOOK.md`, which covers
the base CME outlook model this feature extends.

---

## Table of Contents

- [What This Adds](#what-this-adds)
- [The Hypothesis](#the-hypothesis)
- [Data Sources](#data-sources)
- [Matching Methodology](#matching-methodology)
- [Result](#result)
- [Why It Only Helped a Little](#why-it-only-helped-a-little)
- [How It's Wired Into the App](#how-its-wired-into-the-app)
- [Should You Turn It On?](#should-you-turn-it-on)

---

## What This Adds

A second trained model variant (`data/cme_model_xray.pkl`) that includes two extra features on top of the base
model (`data/cme_model.pkl`, see `docs/CME_OUTLOOK.md`):

- `flare_flux` — peak X-ray flux (W/m²) of the flare associated with the CME, if one was found
- `flare_data_available` — whether real flare data exists for this event's era (see [coverage gap](#data-sources))

Both models are trained, evaluated, and saved side-by-side in `cme_model.ipynb`. The live app has a sidebar toggle
("Include X-ray flare data," off by default) that switches between them.

## The Hypothesis

CMEs paired with a strong flare tend to be faster and more energetic — the idea was that flare class might act as a
proxy for how "significant" the underlying eruption was, on top of what the LASCO kinematics (speed, width, etc.)
already capture, and might help close some of the gap identified in `docs/CME_OUTLOOK.md`: neither CDAW nor CACTus
can see a CME's internal magnetic field orientation, which is the actual dominant driver of geoeffectiveness.

## Data Sources

**Historical (training):** NOAA NGDC's classic fixed-width GOES XRS flare report
(`ngdc.noaa.gov/.../goes-xrs-report_{year}.txt`), one file per year. **Coverage gap: 1996–2016 only** — nothing
newer exists in this format (`goes-xrs-report_2017.txt` and later all return 404). For CMEs from 2016 onward
(31.5% of the training set), `flare_flux` is imputed with the median of matched flares from the covered era, and
`flare_data_available=0` flags those rows so the model can learn to discount the feature rather than treat "no
flare found" as a real signal for the whole uncovered period.

**Live (serving):** NOAA SWPC's 7-day flare feed (`services.swpc.noaa.gov/json/goes/primary/xray-flares-7-day.json`)
— reliable, always current, no coverage gap (candidate CMEs in the live banner are always <5 days old, comfortably
inside this window). Uses the `max_xrlong` field directly (NOAA's own computed peak flux in W/m²) rather than
re-deriving it from a class letter, since it's unambiguous and already numeric.

## Matching Methodology

For each candidate CME, search a window of **2 hours before to 1 hour after** its onset time for flares, and take
the maximum flux found. If none found (and the era is covered), `flare_flux = 0`, `flare_data_available = 1` — a
real "no flare" rather than missing data.

This is a **time-proximity match only** — it does not check that the flare and CME originated from the same solar
active region (would require cross-referencing heliographic coordinates, which the CME catalogs don't reliably
provide). This is a real methodological limitation, not just a data-coverage one — see below.

## Result

Measured on the same chronological holdout as the base model (756 test events, 2023-05 to 2026-02):

| Metric | Base model | + X-ray flare | Change |
|---|---|---|---|
| Classifier AUC | 0.609 | 0.609 | None |
| Brier score | 0.180 | 0.180 | None |
| Precision/recall @0.3 | 37% / 26% | 40% / 26% | Slight precision gain |
| Precision/recall @0.5 | 65% / 11% | 62% / 8% | Slightly worse |
| Severity MAE | 42.0 nT | **40.9 nT** | Small real improvement (~2.6%) |
| Arrival MAE | 13.3h | 13.4h | Unchanged (expected — flares don't inform transit time) |
| `flare_flux` feature importance | — | **2.9%** (11th of 17 features) | — |

**Verdict:** small, real improvement to severity estimates only. No improvement to storm-probability accuracy
(AUC/Brier unchanged). Not the breakthrough the hypothesis was hoping for.

## Why It Only Helped a Little

Investigated with real numbers, not just theory — three compounding reasons, in order of impact:

**1. Over half the "covered" events had no flare match at all.** Even restricted to 1996–2016 (where flare data
exists), **52.3%** of candidate CMEs found *zero* flares within the ±2h/1h matching window — genuinely no match,
not imputed. Combined with the 31.5% from 2016–2023 with no coverage at all, only about **33% of training rows**
carried a real, matched flare value. Two-thirds of the feature was effectively noise/filler. This likely reflects
real physics too, not just a matching-window problem — many halo CMEs are "stealth" eruptions (filament eruptions
with no sharp accompanying flare signature).

**2. What signal it does carry overlaps with features the model already had.** Log(flare_flux) correlates **r=0.38**
with `linear_speed` among the events that did match — faster CMEs tend to have more intense associated flares,
which is exactly the kind of redundancy that makes gradient boosting down-weight a feature: it's not bringing
independent information, it's a noisier restatement of something the model could already see.

**3. Even where cleanly matched, flare intensity barely predicts what actually matters.** Correlation between flare
flux and eventual storm severity (`storm_dst`), restricted to only the clean matched cases: **r=-0.10**. This is
the direct confirmation of the theoretical point above: X-ray flux measures the flare's *energy release*, not the
ejected flux rope's *magnetic orientation* — which is what actually governs geoeffectiveness. Even in the
best-case, cleanly-matched subset, flare intensity just doesn't carry much of that signal.

So the small gain that *was* measured (severity MAE 42.0→40.9 nT) is roughly the honest ceiling of what flare
energy alone can contribute, given it's a real but weak and heavily diluted proxy for the thing that actually
matters.

## How It's Wired Into the App

In `app.py`:

- `fetch_goes_flares()` — cached (30 min TTL) fetch of the live 7-day flare feed, only called when the toggle is on
- `load_cme_model(use_xray)` — loads `cme_model.pkl` or `cme_model_xray.pkl` depending on the toggle
- `compute_cme_outlook(now_ts, use_xray)` — when `use_xray=True`, matches flares per candidate the same way as
  training (±2h/1h window, max flux); when `False`, sets `flare_flux=0.0, flare_data_available=0.0` for every
  candidate and skips the fetch entirely (harmless — the base model's `features` list doesn't include those
  columns, so they're simply never used)
- Sidebar toggle: **"CME Outlook" → "Include X-ray flare data"**, off by default, with the tradeoff stated directly
  in the tooltip
- Banner caveat line states explicitly whether X-ray data was included in the numbers shown, so it's never
  ambiguous which model variant produced a given prediction

## Should You Turn It On?

Marginal either way — it's not going to meaningfully change what the banner tells you. The honest reasons to pick
one:

- **Leave it off (default)** if you'd rather avoid the extra live API call and the added "is this data available
  for this era" complexity, for no real gain in storm-probability accuracy.
- **Turn it on** if you specifically care about the severity estimate being a bit more accurate (42.0 → 40.9 nT
  MAE) and don't mind the extra fetch.

Either way, don't expect the toggle to change whether the model flags a CME as risky — that part is statistically
identical (AUC 0.609 both ways).
