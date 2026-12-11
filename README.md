# IGSC: Identifiability-Gated Semiparametric Cancellation of Cardiac Artifacts in Neonatal EEG

Code, dated validation protocols and infant-level results for the manuscript

> J. Shi, Y. Zhang, L. Chu, Y. Tao, Y. Teng and R. Braun, "Identifiability-Gated Semiparametric Cancellation of Cardiac Artifacts in Reduced-Montage Neonatal EEG," submitted to *IEEE Journal of Biomedical and Health Informatics*.

IGSC removes the heartbeat artifact from four-channel neonatal EEG. All quantities are calibrated on the first 30 s of a recording. A parametric stage (overlap-aware, pre-whitened multichannel template with empirical Bayes beat gains) is combined with two gates based on Cramér–Rao bounds computed on that prefix: they decide whether beatwise slow-wave gains and latencies are estimated or replaced by a local nonparametric median. A local residual correction with per-sample positive-part shrinkage then removes the remaining average error in the 0.5–4 Hz and 8–40 Hz bands.

## Repository Layout

| Folder | Contents |
|:--|:--|
| `stebmf/` | Parametric stage (`st_ebmf.py`), comparators (AAS, OBS; `comparators.py`), semi-simulation core (`experiments.py`, `core.py`, …), the fixed 35/35 training/test split of the 70 development infants (`frozen_model.json`), and the script that extracts the development excerpts (`fetch_official_excerpts.py`) |
| `experiments/` | IGSC, the additional comparators (ARLS, ICA), all evaluation scripts, and **all infant-level result tables** (`*_scores.csv`) and summary tables (`*_tables.md`) used in the manuscript |
| `protocols/` | Holdout and external validation protocols, written and dated before those analyses were run |
| `figures/` | `make_figures.py` regenerates every figure of the manuscript from the result tables |
| `tools/` | `fetch_full.py` downloads the full-length Helsinki recordings (Zenodo 2547147) |

### Where IGSC Is Implemented

| Component | Code |
|:--|:--|
| Parametric stage (ST-EBMF) | `stebmf/st_ebmf.py: st_ebmf` |
| Derivative latency basis | `experiments/st_ebmf_deriv.py` |
| Prefix Cramér–Rao bounds and reliabilities | `experiments/crb.py: prefix_bounds` |
| Local residual correction | `experiments/lrc_v.py: lrc` |
| Gated estimator (before centring) | `experiments/run_final3.py: estimators` |
| **Final estimator (IGSC, with per-channel centring)** | `experiments/run_v31.py` (installs the centred estimator into `run_final3.estimators`, output key `"v3"`) |
| ARLS and ICA comparators | `experiments/baselines2.py` |
| Semi-simulation generator and the eleven mismatch conditions | `experiments/run_supplement.py` |
| Native heartbeat-locked power test (circular-shift null) | `experiments/run_native.py: locked_power` |

**Naming in code and result tables.** The code keeps the internal names used during development: `v3` is the gated estimator before centring, `v31` (and `v3` inside the `final31_*`, `v31holdout_*` and `v31external_*` tables) is the final estimator, called IGSC in the manuscript. "Frozen" in file names means locked, in the manuscript's sense. `st_ebmf` is the parametric stage alone, `aas` is average artifact subtraction, `obs_ov` is OBS with overlap regression, and `bb_ungated` is the ungated broadband template.

## Requirements

Python 3.11 with the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

Each analysis runs single-threaded per infant and parallelizes across infants (`ProcessPoolExecutor`). Calibration and reconstruction of one 180 s four-channel segment take about 0.6 s.

## Quick Reproduction: Tables and Figures From the Included Results (No EEG Needed)

```
cd experiments
python summarize_v31dev.py               # development tables      -> v31dev_tables.md
python summarize_holdout.py v31holdout   # holdout tables          -> v31holdout_tables.md
python summarize_holdout.py v31external  # external cohort tables  -> v31external_tables.md
cd ../figures
python make_figures.py                   # all figures             -> figures/output/
```

`summarize_ladder.py` (component analysis, Table II) also needs the development excerpts, because it times the estimator on one recording.

The scripts import the full analysis stack, which reads the Helsinki seizure annotations at import time. Download the three annotation files (step 1 below) before running them.

## Data

The EEG datasets are public and are not redistributed here. By default all data are expected under `data/` in the repository root. Each location can be overridden with an environment variable.

| Dataset | Source | Expected location (default) | Environment variable |
|:--|:--|:--|:--|
| Helsinki neonatal EEG, seizure annotations (`annotations_2017_A.csv`, `_B.csv`, `_C.csv`) | Zenodo record 2547147 | `data/helsinki_annotations/` | `CGCS_EDFS` |
| Helsinki 600–780 s development excerpts | created by `stebmf/fetch_official_excerpts.py` from Zenodo 2547147 | `data/helsinki_excerpts/` | `CGCS_EXCERPTS` |
| Helsinki full-length recordings (F3, F4, C3, C4, ECG) | created by `tools/fetch_full.py` from Zenodo 2547147 | `data/helsinki_full/` | `IGSC_HELSINKI_FULL` |
| Cork HIE neonatal EEG (`EDF_format.zip`, unpacked so that `edf/EDF_format/ID01_epoch1.edf` exists) | Zenodo record 7477575 | `data/cork/` | `IGSC_CORK` |
| Siena Scalp EEG database (subject folders `PN00`, `PN01`, …) | PhysioNet, siena-scalp-eeg 1.0.0 | `data/siena/` | `IGSC_SIENA` |

`IGSC_DATA` moves the whole `data/` folder at once.

1. Download the three annotation CSV files from Zenodo 2547147 into `data/helsinki_annotations/`.
2. `python stebmf/fetch_official_excerpts.py`: reads the 600–780 s window of all 79 Helsinki EDF files by HTTP range requests and stores F3, F4, C3, C4 and ECG as `eeg{id}_600to780.npz`.
3. `python tools/fetch_full.py`: downloads each Helsinki EDF once, verifies its MD5 checksum against the Zenodo record, and keeps only the five channels (about 1 GB in total).
4. Download Cork and Siena manually from the sources above.

## Full Reproduction

Run from `experiments/`, in this order. Each step writes its infant-level table into `experiments/`; the included tables are what these commands produced for the manuscript. Steps 1–4 are the development analyses that led to IGSC, and steps 5–7 are the locked-estimator evaluations reported in the manuscript.

| Step | Command | Output | Manuscript |
|:--|:--|:--|:--|
| 1 | `python run_supplement.py` | `supplement_scores.csv` (parametric stage, AAS, OBS-Ov and broadband template on 66 scenarios) | Figs. 2–3 comparators |
| 2 | `python run_native.py`; `python run_baselines2.py` | `native_scores.csv`; `baselines2_*_scores.csv` (ARLS, ICA) | Table IV, Fig. 4 |
| 3 | `python run_crb.py` | `crb_validation.csv` | Supplementary S2 |
| 4 | `python run_final2.py`; `python run_final3.py`; `python dev_slowgate.py`; `python dev_slow4.py` | `final2_*`, `final3_*` (component analysis); gate threshold and slow-branch screen on training infants | Table II, Supplementary S3 |
| 5 | `python run_v31.py dev` | `final31_*_scores.csv` | Figs. 2–4, Tables II–IV |
| 6 | `python run_v31.py holdout`; `python run_v31.py external` | `v31holdout_*`, `v31external_*` | Table V, Supplementary S3 |
| 7 | `python seizure_features.py`; `python seizure_v31.py features`; `python seizure_v31.py detect` | `seizure_v31_out/seizure_tables.md` | Fig. 5, Supplementary S5 |
| 8 | the summary scripts of the quick reproduction, plus `python summarize_ladder.py` | `*_tables.md` | all tables |

The semi-simulation and validation runs take hours, and seizure-detection feature extraction over the full recordings takes longer, on a multi-core desktop computer. The summary scripts and the figures take under a minute.

## Figure Files

`make_figures.py` writes `fig1_pipeline` (Fig. 1), `fig2_dev_er` (Fig. 2), `fig3_mismatch_heatmap` (Fig. 3), `fig4_native` (Fig. 4), `fig6_seizure` (Fig. 5) and `fig5_generalisation` (supplementary Fig. S1).

## Validation Protocols

`protocols/HOLDOUT_PROTOCOL.md` and `protocols/EXTERNAL_PROTOCOL.md` give the windows, conditions, methods, statistics and acceptance criteria, which were fixed before the corresponding analyses were run. The manuscript reports every outcome, including the criteria that were not met, and one correction made after the external data had been examined (per-channel centring; see the manuscript, Section IV-E, and Supplementary Section S4).

## License

Code: MIT License (see `LICENSE`). The datasets keep their original licenses.

## Contact

Corresponding author: Liu Chu, College of Electronic and Information Engineering, Tongji University, Shanghai 201804, China (julie.chu.cl@gmail.com).
