# External validation protocol (frozen before execution, 2026-12-09)

Estimator: frozen v3 (see HOLDOUT_PROTOCOL.md, "Estimator freeze"). No parameter is tuned on either
external dataset, and every result is reported.

## Cork neonatal HIE EEG (Zenodo 7477575, CC BY 4.0) — semi-sim external cohort
- One recording per baby: the first one-hour epoch (epoch 1); all 53 babies, reported by background grade.
- Window 600–780 s of the epoch. Channels F3, F4, C3, C4 (referential, as released). 200 Hz recordings
  are resampled to 256 Hz (polyphase 32/25).
- No ECG channel is released. Beat times are therefore taken from Helsinki: Cork baby k (k = 0..52 in
  ID order) borrows the ECG and its R-peak anchors from the 1800–1980 s window of Helsinki study infant
  ids[k mod 70]. Cork's own native ECG artifact is not synchronised with these anchors and acts as
  background. The generator and seeds are as in the development benchmark, keyed by the Helsinki id.
- Endpoint: semi-sim ER for v3 vs AAS, ST-EBMF and ARLS (ARLS receives the borrowed ECG) in every cell
  (none/tl20/leadhet/combo × ρ_ct 0/1 × R 0.5/1/2 × band), with 95% infant-bootstrap intervals.
- Supplementary: native artifact cannot be scored without an ECG. The expert quality notes that mention
  "ECG artefact" are reported descriptively only.

## Siena Scalp EEG (PhysioNet, CC BY 4.0) — adult, native ECG + semi-sim
- 14 subjects, the first EDF file of each. Window 600–780 s from file start; if a seizure (per
  Seizures-list) overlaps it, the first seizure-free 180 s window from 600 s onward in 60 s steps.
- Channels F3, F4, C3, C4 and the first EKG channel. 512 Hz is resampled to 256 Hz (factor 2). R-peaks come
  from the same ecg_anchors detector as Helsinki (no retuning).
- Endpoints: the same semi-sim ER grid; native ECG-locked power (still-detectable, introduced, change %).
- Caveat: adult heart rate (~1.2 Hz vs ~2 Hz) and morphology; the generator's tail latency is not adapted.
  The point is to test robustness, not to claim adult performance.

## Success criteria (set before running)
- Cork: v3 ≥ AAS in at least 90% of slow and core cells, with none significantly worse in the core band.
- Siena: direction reported for semi-sim and native; the dataset is not used to claim superiority if its
  native counts are below 3 detectable subjects.

Note (added during input checks, before any scoring): PN14, PN16 and PN17 have no channel labelled EKG.
Their official Seizures-list channel table names channel 29 "EKG 1"; that channel is used.
