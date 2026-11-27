# S19: modified ODE with a smooth output correction

Code for Online Resource 1, Section S19 (`run_modified_ode.py`). The protocol is in `analysis_plan.md`.

Requirements: Python with numpy, pandas, pyarrow, PyTorch (CPU), scikit-learn and CatBoost. The script uses the S18 pipeline (`../S18`): its source code and person folds are included, and its `data/processed` folder must contain the `_meals.parquet`, `_windows.parquet` and `_windows.npz` files of the `cg_temporal`, `bi_temporal`, `cgmacros` and `shanghai` inputs produced in S18. Processed person-level inputs are not included.

```powershell
python run_modified_ode.py ../S18 results_s19
```

If the earlier S18 hybrid forecasts are available locally, add their folder with `--previous-training`. This optional contextual comparison does not enter model training or the new comparisons; without it, the `previous_hybrid` fields of the output JSON are not produced.

The output JSON contains all training settings, the numbers of observed targets and persons, the RMSE and MAE of every model at 30, 60, 90 and 120 min, and the paired person-bootstrap differences; a CSV summarises the same comparisons.
