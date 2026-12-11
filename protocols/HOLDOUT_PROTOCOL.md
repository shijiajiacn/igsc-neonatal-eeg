# Clean holdout protocol (frozen before execution, 2026-12-09)

Purpose: evaluate the frozen v3 estimator (run_final3.estimators, REL_G=0.25, PAR/NON/CORE
as committed) on data that played no part in v2/v3 development. No parameter is changed
after this file is written; every result is reported, including unfavourable ones.

## Holdout sets
- **H1, unseen infants:** {1, 5, 14, 38, 39, 41, 50, 63, 69}, window 600–780 s. These were
  reserved during the original pipeline development and never entered the v2/v3 screens.
  Any infant whose ECG anchors fail is reported as skipped.
- **H2, time-disjoint windows:** all 70 study infants, windows 1800–1980 s and 2700–2880 s.
  These do not overlap the 600–780 s window used in development, and every recording is at
  least 3133 s long. The primary H2 report is the 35 frozen TEST infants; the 35 TRAIN
  infants are reported separately.

## Fixed settings (identical to the development benchmark)
- Calibration window 0–30 s; scoring window 60–175 s (relative to the start of the window).
- Pulse generator and seeds as in run_supplement, keyed by infant id.
- Mismatch conditions: none, tl20, leadhet, combo; ρ_ct ∈ {0, 1}; R ∈ {0.5, 1, 2}.
- Methods: v3, ST-EBMF, AAS (local median), ARLS (ECG reference).
- Native artifact: ECG-locked power against 100 circular-shift nulls (seed 424242+sid).
  "Still detectable" means locked power above the 95th percentile of the null.

## Primary endpoints
1. ER difference v3 − AAS in each cell (condition × ρ × R × band): median, 95% infant-level
   bootstrap interval (2000 resamples, seed 570181), and wins/losses (interval excludes 0).
2. Native artifact, both bands: number of infants still detectable for v3, AAS and raw.

## Success criteria (set before running)
- The holdout reproduces the development direction: v3 ≥ AAS in at least 90% of slow and
  core cells, with no cell significantly worse in the core band.
- Native slow band: v3 still-detectable count no more than AAS + 2.

## Estimator freeze (recorded before running the holdout)
The training-only screen of the nonparametric slow branch (dev_slow4.py, dev_slow4_log.txt) found no variant
meeting the pre-set rule (slow ER within 0.1 dB of current in every cell). v3 is therefore frozen unchanged.
The native slow-band trade-off (shorter window: better native tracking, 0.3–0.7 dB semi-sim loss) is reported
as a limitation.
