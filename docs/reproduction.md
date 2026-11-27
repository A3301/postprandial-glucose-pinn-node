# Re-run of the reported models and prediction-interval analyses

This note documents the re-run of the S1, S3 and S4 models (Online Resource 1, Section S20) and the prediction-interval analyses (Sections S13 and S16, Tables S4–S4c). The scripts are in `repro/`; their outputs are in `results/reproduction/`.

## Why a re-run

The original run did not keep per-seed predictions of the hybrid models. To compute the prediction intervals on persons the models had not seen, the hybrid seed spread and the Parkes type-2 grid, all S1, S3 and S4 models were trained again with the configurations recorded in `experiments/log_published.csv`, without re-tuning. The point estimates reported in the article are those of the original run (`results/published/`).

## Environment

Python 3.12 with the package versions pinned in `requirements.txt` (the original run used Python 3.13.5), CPU only. Threads per job, set with the environment variable `BIOMED_THREADS`:

| Scenario | Threads | Script |
|---|---|---|
| S1 (CGMacros, new persons) | 3 | `repro/run_all_s1.sh` |
| S3 (BIG IDEAs) | 3 | `repro/run_all_ext.sh` |
| S4 (ShanghaiT2DM) | 2 | `repro/run_all_ext.sh`, hybrids with `repro/run_s4_hybrids_thr2.sh` |

The original S4 run used two threads per job: with three threads, the S4 XGBoost and LSTM results differ, with two they are identical.

## Data preparation

- CGMacros: `repro/prepare_cgmacros_only.py`, then `repro/prep_cgmacros_only.py` (windows, folds and summary are compared with the published ones).
- BIG IDEAs: `repro/run_bigideas_prep.sh` (archive check and extraction, 1-min summaries, windows; the summary is compared with the published one).
- ShanghaiT2DM: `src/prep_shanghai.py` (see `data/README.md`).

## Reproducibility

All non-hybrid models reproduce the reported results exactly, including the number of training epochs of the neural baselines. The hybrid models do not reproduce bit for bit, because floating-point summation order (number of threads, hardware) changes the training trajectory; the 60-min RMSE of the proposed model differed by −0.41 (S1), −0.55 (S3) and −0.09 (S4) mg/dL from the reported values. Comparison tables: `results/reproduction/s1/compare_horizons.csv`, `results/reproduction/phase5/s3_external.csv`, `results/reproduction/s4/compare_published.csv`, summary in `results/reproduction/tables/table_S17_reproduction.csv`.

## Prediction intervals

| Analysis | Script | Output |
|---|---|---|
| S1 intervals, calibration on the other test persons of the same outer fold and sensitivity variants | `repro/s1_conformal_recal.py`, `repro/s1_conformal_compare.py` | `results/reproduction/s1/conformal/` |
| S3 and S4 intervals: local and transported calibration | `repro/ext_conformal.py` | `results/reproduction/external/conformal/` |
| Personalised intervals from three context days | `repro/conformal_adaptive.py` | `results/reproduction/external/adaptive/` |
| Tables of Online Resource 1 (S4, S4a–S4c, S17–S19) | `repro/paper_tables_conformal.py` | `results/reproduction/tables/` |

No model is retrained in these analyses; they use the saved cold-start forecasts of the re-run.
