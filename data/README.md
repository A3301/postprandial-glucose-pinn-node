# Data sources

No study data are stored in this repository. Download each dataset from its original source, verify the checksum, and place it as shown. The pipeline (`reproduce.ps1`) treats `archives\` as read-only and writes everything else under `data\`.

| Dataset | Version / file | Source (DOI) | Licence | Place under |
|---|---|---|---|---|
| CGMacros | v1.0.0, `cgmacros_1.0.0.zip` | PhysioNet, https://doi.org/10.13026/3z8q-x658 | CC BY-NC-SA 4.0 | `archives\cgmacros_1.0.0\` |
| BIG IDEAs Lab Glycemic Variability and Wearable Device Data | v1.1.3, `big-ideas-glycemic-wearable_1.1.3.zip` | PhysioNet, https://doi.org/10.13026/aw6y-fc44 | Open Data Commons Attribution License v1.0 | `archives\big-ideas-glycemic-wearable_1.1.3\` |
| ShanghaiT2DM and ShanghaiT1DM | `diabetes_datasets.zip` (3,738,354 bytes) | figshare, https://doi.org/10.6084/m9.figshare.c.6310860 | CC BY 4.0 | `data\external\shanghai\` (extract to `raw\`, skip `__MACOSX`) |
| USDA FoodData Central, FNDDS survey foods | `FoodData_Central_survey_food_csv_2024-10-31.zip` | https://fdc.nal.usda.gov/download-datasets/ | U.S. government work (public domain; verify on the USDA site) | `data\external\fndds\` (CSV files to `raw\`) |

## Checksums (SHA-256)

| File | SHA-256 |
|---|---|
| `diabetes_datasets.zip` | `59b5f5c4053a32bb6b7827844a0191597dc82228fe88ce332a189fdfc659c4cb` |
| `FoodData_Central_survey_food_csv_2024-10-31.zip` | `5ccc25ec2777a8982fbb61378a42f415316173eb11e48c9a8ba4cb19f5a4f29c` |
| CGMacros and BIG IDEAs | use the `SHA256SUMS.txt` published by PhysioNet with each project; `src/verify_archives.py` checks them |

## Dataset papers (please cite)

Citation records are provided in `data/dataset_citations.bib`.

## Notes

- The CGMacros public 1-min CGM series are linear interpolations between native readings. The pipeline recovers native readings (`src/prep_phase2.py`) before building windows.
- The timestamps of all datasets are de-identified (shifted).
- PhysioCGM is not used.
