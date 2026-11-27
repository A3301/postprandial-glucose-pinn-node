# S17: additional robustness and transport analyses

Code for Online Resource 1, Section S17: native-reading phase estimation at the forecast origin, equal-meal-information ODE comparisons in BIG IDEAs and ShanghaiT2DM, and the glucose-history-only reference on D1NAMO.

Requirements: Python with numpy, pandas, scipy, scikit-learn, pyarrow, PyTorch (CPU), openpyxl, xlrd and requests (versions in `environment.json`). No study data are included; see `../../data/README.md` for the sources.

1. Copy this folder to a writable location.
2. Put the processed CGMacros windows (`cgmacros_windows.parquet`, `cgmacros_windows.npz`, produced by the main pipeline) in `data/processed`, and the FNDDS macronutrient table (`fndds_macros_per100g.csv`) in `data/external/fndds`.
3. Run, in PowerShell, with `$project` the project folder that holds the source archives and `$d1namo` the D1NAMO v1.2.0 folder:

```powershell
python src/s17_inputs.py $project
python src/s17_baseline.py $d1namo results/s17
python src/s17_shanghai_source.py
foreach ($model in @('full','neural_ode')) {
    foreach ($seed in 0..2) {
        python src/s17_matched.py training/bigideas --variant $model --seed $seed --log configs/external_config.csv
        python src/s17_matched.py training/shanghai --variant $model --seed $seed --log configs/external_config.csv --shanghai
    }
}
python src/s17_matched.py training/bigideas --consolidate results/s17
python src/s17_matched.py training/shanghai --consolidate results/s17 --shanghai
```

`s17_shanghai_source.py` downloads the ShanghaiT2DM archive from figshare and checks its SHA-256 checksum; only the type 2 diabetes tables are used. ODE training runs on the CPU with two threads per job. Confidence intervals use 5,000 person-level bootstrap resamples of the fixed per-person forecasts.
