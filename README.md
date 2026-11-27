# Postprandial glucose forecasting with a physics-informed neural ODE

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24588241.svg)](https://doi.org/10.5281/zenodo.24588241)

Code, configurations, frozen analysis plans, experiment log and aggregate results for the article

> **Physiological priors in postprandial glucose forecasting: a leakage-controlled, three-cohort benchmark of a hypernetwork-personalised neural ODE against gradient boosting** (submitted to *Interdisciplinary Sciences: Computational Life Sciences*).

The study compares a physics-informed neural ordinary differential equation (ODE) with hypernetwork personalisation against 13 methods, including tuned gradient boosting and a physics-free neural ODE, for post-meal glucose forecasting. Development used CGMacros; external evaluation used BIG IDEAs and ShanghaiT2DM. All negative results are reported.

Version 1.2. The figures in `figures/paper` and their code match the submitted article; the plotted values and all results are unchanged from version 1.0.

## Authors

- Ali Yildiz, Department of Electrical and Electronics Engineering and AURALab, Mersin University, Mersin, Türkiye. ORCID [0000-0003-3904-6017](https://orcid.org/0000-0003-3904-6017)
- Ali Akdagli (corresponding author), Department of Electrical and Electronics Engineering and AURALab, Mersin University, Mersin, Türkiye. ORCID [0000-0003-3312-992X](https://orcid.org/0000-0003-3312-992X)
- Huseyin Yanik, Department of Computer Technology and Information Systems, Erdemli School of Applied Technology and Management, Mersin University, Mersin, Türkiye. ORCID [0000-0002-4386-5536](https://orcid.org/0000-0002-4386-5536)

## Contents

| Folder | Content |
|---|---|
| `src/` | Data preparation, models (hybrid ODE, comparators), training, evaluation and figures |
| `configs/` | Person-level folds and the ShanghaiT2DM food-mapping rules |
| `experiments/` | Experiment log (`log.csv`; `log_published.csv` is the log of the runs reported in the article) |
| `docs/` | Frozen analysis plan (`analysis_plan.md`, written and frozen in Turkish), plan freeze record, data checks, reproduction notes (`reproduction.md`) |
| `repro/` | Re-run of the S1, S3 and S4 models with the recorded configurations, and the prediction-interval analyses (Online Resource 1, Sections S13, S16 and S20) |
| `supplementary_analyses/` | Code for Online Resource 1, Sections S17 (robustness and transport checks), S18 (matched-history chronological replay) and S19 (modified ODE) |
| `results/published/` | Aggregate results reported in the article (original run) |
| `results/reproduction/` | Aggregate results of the re-run and of the prediction-interval analyses |
| `figures/paper/` | Article figures |
| `data/` | Data sources, licences and checksums (no data) |

Not included: the study data (download them from the original sources, see `data/README.md`); row-level derived data such as per-window predictions and per-person parameters (CGMacros is licensed CC BY-NC-SA 4.0; the pipeline regenerates them); model weights; and the Chronos-Bolt-Tiny weights used in S18 (downloaded from Hugging Face at a fixed commit).

## Quick start

Windows PowerShell, CPU only:

```powershell
.\reproduce.ps1 -Setup     # create .venv and install requirements.txt
.\reproduce.ps1 -List      # pipeline steps
.\reproduce.ps1            # full pipeline, after placing the data as described in data/README.md
```

The re-run of the reported models and the prediction-interval analyses are described in `docs/reproduction.md`. Hybrid-model training is sensitive to the number of CPU threads; the thread counts used are given there.

## Licences

- Code (`src/`, `repro/`, `supplementary_analyses/`, scripts): MIT License (`LICENSE`).
- Documentation, aggregate results and figures (`docs/`, `results/`, `figures/`): CC BY 4.0. Aggregate results derived from CGMacros are summary statistics only.
- Data: not redistributed; each dataset keeps its own licence (`data/README.md`).

## Citation

Archived on Zenodo: version 1.2, https://doi.org/10.5281/zenodo.24590862 (all versions: https://doi.org/10.5281/zenodo.24588241; version 1.1: https://doi.org/10.5281/zenodo.24589987; version 1.0: https://doi.org/10.5281/zenodo.24588242). See `CITATION.cff`. Please also cite the original datasets (`data/dataset_citations.bib`).
