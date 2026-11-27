# S18: matched glucose and meal history (chronological replay)

Code for Online Resource 1, Section S18. The plan is in `analysis_plan.md`; the locked ODE settings are in `configs/locked_ode_config.csv`; `training/*.json` hold the per-split settings, selection traces and seed results of the runs reported in the article.

Requirements: Python with numpy, scipy, pandas, scikit-learn, pyarrow, PyTorch (CPU) and CatBoost (versions in `environment.json`). The foundation-model reference also needs the `chronos-forecasting` package; its weights (amazon/chronos-bolt-tiny, commit f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f) are downloaded from Hugging Face and are not included. No study data are included.

For ShanghaiT2DM, put the processed `cgmacros` and `shanghai` inputs of the main pipeline (`*_meals.parquet`, `*_windows.parquet`, `*_windows.npz`) in `data/processed`. The chronological CGMacros and BIG IDEAs inputs are rebuilt from the source archives:

```powershell
$project = '<folder with the source archives>'
New-Item -ItemType Directory -Force results | Out-Null
python src/temporal_inputs.py $project
python src/phase_buffer.py $project results
foreach ($fold in @('0','1','2','3','4','bi','sh')) {
    foreach ($model in @('full','neural_ode','catboost')) {
        python src/temporal_fit.py training --fold $fold --model $model --config-path configs/locked_ode_config.csv
        if ($LASTEXITCODE -ne 0) { throw "Training failed $fold $model" }
    }
}
foreach ($fold in @('bi','sh')) {
    python src/temporal_fit.py training --fold $fold --model no_physloss --config-path configs/locked_ode_config.csv
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed $fold" }
}
python src/temporal_chronos.py training model_weights
python src/temporal_lstm.py training
python src/temporal_fit.py training --summarize results
```

Training runs on the CPU. Person-level bootstrap resampling uses a fixed random seed and 5,000 repetitions.
