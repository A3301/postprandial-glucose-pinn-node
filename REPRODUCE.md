# Reproducing the study (CPU only, Windows PowerShell 5.1)

Post-meal glucose forecasting with a physics-informed neural ODE + hypernetwork (CGMacros development, BIG IDEAs external evaluation). Analysis plan: `docs/analysis_plan.md` (frozen v1). Reporting: `manuscript/tripod_ai_checklist.md`, model card: `manuscript/model_card.md`.

## 1. Requirements

- Windows, PowerShell 5.1 (`powershell.exe`). No GPU is needed or used.
- Python 3.13 (developed with 3.13.5). Packages are pinned in `requirements.txt` (PyTorch `2.15.0+cpu`, torchdiffeq, xgboost, catboost, statsmodels, pyarrow, ...). The `+cpu` torch wheel comes from `https://download.pytorch.org/whl/cpu`, which `reproduce.ps1 -Setup` adds as an extra index.
- Disk: BIG IDEAs expands to about 36.7 GB of CSV before summarisation (see `docs/faz_0_rapor.md`); the project deleted raw signal CSVs after summarising to save space. Keep roughly 60 GB free for a clean run. RAM: the project machine had 7.9 GB total; scripts stream data in chunks. PhysioCGM is **not** needed (optional task G3, not part of this pipeline).
- Place the source archives, unmodified, under `archives\` (treated as read-only):
  - `archives\cgmacros_1.0.0\cgmacros_1.0.0.zip` (+ `verification.json`, `SHA256SUMS.txt`)
  - `archives\big-ideas-glycemic-wearable_1.1.3\big-ideas-glycemic-wearable_1.1.3.zip` (+ `SHA256SUMS.txt`)

## 2. Data access

Both datasets are hosted on PhysioNet; the PhysioNet project pages and the AWS Open Data registry list them as open access (no credentialing step or data use agreement was visible in the search results). The live PhysioNet pages were not opened to confirm sign-in requirements: confirm before relying on this.

| Dataset | Source | Licence as listed in the AWS Open Data registry (verify on PhysioNet) |
|---|---|---|
| CGMacros v1.0.0 | https://physionet.org/content/cgmacros/1.0.0/ | CC BY-NC-SA 4.0 |
| BIG IDEAs Lab Glycemic Variability and Wearable Device Data v1.1.3 | https://physionet.org/content/big-ideas-glycemic-wearable/ (DOI 10.13026/aw6y-fc44) | Open Data Commons Attribution License v1.0 |

The data are date/time-shifted. Cite the dataset papers (`KAYNAKLAR/glukoz_setleri_atif.bib`). Raw and derived data are not stored in git.

**S4 (second external validation, plan addendum 10).** Two further public downloads, kept outside `archives\` (checksums in each folder's `indirme_manifest.csv`):

| Data | Source | Licence | Local path |
|---|---|---|---|
| ShanghaiT2DM (Zhao et al. 2023, Sci Data 10:35) | figshare collection 10.6084/m9.figshare.c.6310860, file `diabetes_datasets.zip` (3.6 MB, MD5 4bfb61cfa506b48155fd9e841ee48e21) | CC BY 4.0 (figshare record) | `data\external\shanghai\` (extract to `raw\`, skip `__MACOSX`) |
| USDA FoodData Central, FNDDS survey foods | `https://fdc.nal.usda.gov/fdc-datasets/FoodData_Central_survey_food_csv_2024-10-31.zip` (3.2 MB) | public domain (USDA); not re-verified here | `data\external\fndds\` (CSV files to `raw\`) |

## 3. One-command run

```powershell
# from the project root
.\reproduce.ps1 -Setup          # first time only: creates .venv and installs requirements.txt (needs internet)
.\reproduce.ps1                 # full pipeline
.\reproduce.ps1 -List           # step names
.\reproduce.ps1 -DryRun         # print the commands only
.\reproduce.ps1 -From prep_phase2 # resume at a step (earlier steps skipped)
.\reproduce.ps1 -From hybrid_full -To hybrid_ctxmod -Threads 2
```

Options: `-Threads N` sets `$env:BIOMED_THREADS` if it is not already set (default 2; read by `src/exp.py:set_threads`), `-Cores N` pins the pipeline to N logical cores at below-normal priority (default 2, about 50 % of a 4-core CPU; `0` removes the cap), `-Crc` adds the slow full-CRC archive test, `-To <step>` stops after a step. Each step stops the pipeline on a non-zero exit code and prints the resume command.

### Steps (in order)

| Step | Script | Purpose |
|---|---|---|
| `verify_archives` | `src/verify_archives.py` | SHA-256/zip checks of `archives\` -> `docs/data_verification.csv` |
| `prepare_raw` | `src/prepare_raw.py` | copy to `data/raw`, verify, extract -> `docs/archive_extraction.json` |
| `bigideas_to_parquet` | `src/bigideas_to_parquet.py` | stream 36.7 GB CSV into 1-min Parquet -> `data/interim/bigideas` |
| `eda_phase0` | `src/eda_phase0.py` | Phase 0 EDA -> `results/eda`, `figures/eda` |
| `prep_phase2` | `src/prep_phase2.py` | native CGM readings, 5-min grid, meals, windows, folds -> `data/processed`, `configs/folds_cgmacros.json`, `results/phase2` |
| `tabular` | `src/baselines/run_tabular.py` | persistence, linear, ridge (CGM), XGBoost, CatBoost (S1, S3) |
| `neural` | `src/baselines/run_neural.py` | LSTM, TCN, Transformer (S1, S3) |
| `arima` | `src/baselines/run_arima.py` | ARIMA / ARIMAX |
| `physio` | `src/baselines/run_physio.py` | physiology-only model (population, per-person) |
| `hybrid_full`, `hybrid_ctxmod`, `hybrid_neural_ode` | `src/run_hybrid.py` | proposed model and two competitors (S1, S3; S2 variants are produced by the same run) |
| `hybrid_no_physloss`, `_no_corr`, `_no_hyper`, `_no_static`, `_no_activity`, `_hba1c` | `src/run_hybrid.py` | ablations, reuse best configs of `full` (`--cfg-from full`, 1 seed) |
| `nfp` | `src/run_nfp.py` | Neighbour Fusion Personalisation on every base model with S1 predictions (`*__S2_nfp_ctx3`, `*__S2_nfp_online`) |
| `check_dt` | `src/check_dt.py` | RK4 step check (2.5 vs 1 min) -> `results/phase4/dt_check.json` |
| `h4` | `src/h4_params.py` | person parameters vs clinical markers -> `results/phase5/h4_*.csv`, `figures/paper/fig_h4_params.*` |
| `evaluate` | `src/evaluate.py` | metrics, CIs, tests, conformal coverage -> `results/phase5/*.csv` |
| `prep_sensitivity` | `src/prep_sensitivity.py` | windows for meal-merge rules 0 and 60 min -> `data/processed/cgmacros_m{0,60}_*` |
| `sensitivity` | `src/run_sensitivity.py` | Libre, merge 0/60, incl. future meals (persistence, CatBoost, proposed) -> `results/phase5/sensitivity*.csv` |
| `prep_shanghai` | `src/prep_shanghai.py` | S4: ShanghaiT2DM windows (CGMacros Libre format), food items -> FNDDS macros via `configs/shanghai_food_rules.csv` -> `data/processed/shanghai_*`, `results/s4/food_items.csv` |
| `s4_train` | `src/run_s4.py --train` | S4: 9 models trained on all CGMacros Libre windows (no HR/activity) -> `results/preds/s4/` |
| `s4_eval` | `src/run_s4.py --eval` | S4 tables, tests, H4 replication -> `results/s4/` |
| `fig_schema` | `manuscript/fig_model_schema.py` | Figure 1 (model schema) |
| `figures` | `src/figures.py` | Figures 2-7 -> `figures/paper/` |

The baseline and hybrid steps replicate `experiments/queue_phase3_4.ps1` and `experiments/queue_phase4_resume.ps1` (same scripts and arguments). Do not run both at once.

**Runtime:** several hours on a 4-core CPU for the full set of training steps (neural baselines and hybrid variants dominate). Exact timings are not claimed here: per-run wall and CPU seconds are recorded in `experiments/log.csv`.

## 4. Determinism and seeds

Seeds are fixed inside the scripts; there is no seed command-line option.

| Component | Seed |
|---|---|
| Fold assignment (`StratifiedGroupKFold`), preprocessing, EDA | 0 (`src/prep_phase2.py`, `src/eda_phase0.py`) |
| Inner person-level validation split | 0 (`src/dataset.py:inner_split`, called with seed 0) |
| Tabular models | 0 (`src/baselines/run_tabular.py`) |
| Neural baselines | tuning seed 0; final models seeds 0, 1, 2, predictions averaged |
| Hybrid models | tuning seed 0; final seeds 0, 1, 2 (`SEEDS`), averaged; ablations `--n-seeds 1` (seed 0) |
| Physiology-only model | `torch.manual_seed(0)` |
| Bootstrap | 2,000 resamples, seed 0 (`src/metrics.py`) |

Results can still differ slightly across machines, BLAS/thread counts and library versions (floating-point reductions in multi-threaded PyTorch/XGBoost/CatBoost); thread count is therefore recorded via `BIOMED_THREADS`. Bitwise reproducibility is not claimed.

## 5. Directory layout and outputs

```
archives\                 source archives (read-only; not in git)
data\raw\             extracted copies (git-ignored)
data\interim\         BIG IDEAs 1-min Parquet summaries
data\processed\       {cgmacros,bigideas}_{grid,meals,windows}.parquet/.npz
src\                  pipeline code (baselines\, run_hybrid.py, evaluate.py, ...)
configs\              folds_cgmacros.json (person-level fold assignment)
experiments\          queue_phase3_4.ps1, log.csv (every run), logs\reproduce_<step>.log
results\eda, phase2     EDA tables, preprocessing summary
results\preds\        <model>__<scenario>.npz predictions (inputs of evaluate.py)
results\phase5\         final tables (s1_*.csv, s2_personalisation.csv, s3_*.csv)
figures\              EDA and manuscript figures
docs\                 phase reports, frozen analysis plan, literature tables
manuscript\           draft, TRIPOD+AI mapping, model card
```

Logs: `experiments\logs\reproduce_<step>.log` per step and `experiments\logs\reproduce.log` (start/end/exit codes).

## 6. Notes

- Phase reports with all results: `docs/faz_3_rapor.md` (baselines), `docs/faz_4_rapor.md` (proposed model), `docs/faz_5_rapor.md` (evaluation, sensitivity).
- Sensitivity runs reuse the per-fold configurations selected in the primary analysis (CatBoost from `experiments/log.csv`, hybrid from `results/preds/full__S1.npz`), so `sensitivity` must run after `tabular` and `hybrid_full`.
- Running `reproduce.ps1` fully re-executes training. Do not start it while other long jobs occupy the CPU.
- Word versions of the manuscript and supplement (figures embedded, references formatted by citeproc): `.venv\Scripts\python.exe manuscript\tools\build_docx.py` -> `manuscript\build\`. Requires Pandoc >= 2.11 on PATH; pass `--csl <file>` for a journal citation style.
