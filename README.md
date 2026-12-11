# Evaluating public building retrofit programmes with open administrative data

Reproduction code for the paper *Evaluating public building retrofit programmes with open administrative data: Evidence and limits from South Korea*.

The repository holds the code that produces the paper's numbers, tables and figures, the analysis plan, the collection manifests, the aggregate result files and the project–parcel–register crosswalk. Raw data are not redistributed (see *Data*).

## Submission snapshot

This snapshot corresponds to the Energy Policy submission package dated 11 December 2026. The article cites this snapshot in its data availability statement. Supplementary material S1 is included in `paper/Supplementary_material_S1.pdf`.

| Submission file | SHA-256 |
|---|---|
| Manuscript.pdf | `1c9b84d104f0858ca07b582cf642c34be6e16e08109b71584318f42def5c8fc3` |
| Supplementary_material_S1.pdf | `4fbd00f7f5f40290ddf9aae831f6f77555d4826d6f80ac1feae33b87186436bd` |
| Source_LaTeX.zip | `78304a71637d09dbe9e18d8bb53f265cc6e85488e2b0e228ea7b46cb276ae5c7` |


## Layout

| Path | Content |
|---|---|
| `src/s01`–`s03`, `s07` | data collection: project records, address → parcel → building register, monthly electricity and gas |
| `src/s04`–`s06` | panel, estimators (stacked DiD, imputation), counterfactual models, benchmark |
| `src/a_*`, `v*`, `ep_*`, `pi_*` | descriptives, robustness checks, linkage audit, agency comparison |
| `src/r3_*`, `r4*`, `x08*`, `x09*` | main event study, sensitivity analysis, benchmark and the remaining reliability checks (`x01`, `x03` hold helpers for `x08`) |
| `paper/` | figure and Appendix D scripts; `Supplementary_material_S1.pdf` (analysis history and table-to-file map) |
| `results/` | aggregate result files behind the paper; no building-level rows |
| `plan/analysis_plan.md` | analysis plan fixed before the main estimates |
| `manifests/` | SHA-256 manifests of the collected records and bulk files |

The analysis history (what was pre-specified, what changed after which results were seen, and how the sample and estimator changed from the earlier panel) is documented in Supplementary material S1 of the paper.

## Tables and figures

Numbering as in the submitted manuscript; Supplementary material S1 (section S1.5) gives the same map.

| Paper | Script | Result file |
|---|---|---|
| Fig. 1 | `a_attrition.py` | `a_attrition.csv` |
| Table 1 | `a_analysed_vs_all.py`, `ep_aggregates.py` | `a_analysed_vs_all.csv`, `ep_use_grade_counts.csv` |
| Table 2 | `a_balance_within.py`, `v3_balance.py`, `a_cohort_split.py` | `a_balance_within.csv`, `v3_smd.csv`, `v3_table.csv`, `a_cohort_split.json` |
| Table 3 | `r3_analysis.py`, `s04_analysis.py`, `a_gas_daycare.py` | `r3_main.json`, `G7_imputation.{csv,json}`, `a_gas_heated_daycares.json` |
| Fig. 2, Table D.1 | `r3_benchmark.py`, `v6_benchmark_table.py`, `x09_es_benchmark.py` | `r3_benchmark_summary.csv`, `v6_benchmark_table.csv`, `x09_es_benchmark_summary.json`, `x09_es_benchmark_reps.csv` |
| §4.2, fit criterion | `x08_ep_v3.py`, `x08b_fit_split.py` | `x08_ep_summary.csv`, `x08_ep_ashrae_summary.csv`, `x08b_fit_split_summary.csv` |
| Fig. 3 | `r3_descriptive.py`, `r3_byyear.py` | `r3_calendar_profile.csv`, `r3_calendar_by_selection_year.csv` |
| Fig. 4 | `r3_analysis.py` | `r3_event_long.csv` (panel a); `r3_fig4b_bins.csv` (panel b: buildings by 10-point interval of the building-level change, with the numbers beyond −80% and +80% in the first and last rows) and `r3_main.json` (`distribution`: median, numbers of large falls and rises). The release counts are recovered from the original vector plot, with both tails inferred from the archived totals. The building-level file is not distributed |
| Table 4 | `r3_analysis.py`, `r3_honest.py`, `r3_balance.py`, `a_r5_placebo.py`, `r3_es_variants.py`, `r4b`–`r4d_analyses.py`, `v5_*.py` | `r3_main.json`, `r3_honestdid*.csv`, `r3_balance.json`, `a_r5_placebo.csv`, `r3_es_variants.csv`, `r4b_analyses.json`, `r4c_mislink_es_summary.csv`, `r4d_analyses.json`, `v5_*.{csv,json}` |
| Fig. 5 | `r3_honest.py` | `r3_honestdid.csv` |
| Tables D.2–D.4 | `paper/make_appD.py` and the scripts above | inputs listed in the script and in S1 |
| Table D.5 | `r3_benchmark.py`, `x08c_ownhist_by_start.py` | `x08c_ownhist_by_start_summary.csv` |
| Table D.7 | `a_keei_compare.py` | `a_keei_compare.csv` |

`x08b`, `x08c` and `x09` were added after the main results were known (post hoc in S1); they reuse the benchmark's draws and write their building-level files (`x08b_fit_split.csv`, `x08c_ownhist_by_start.csv`) to `results/` without distributing them.

## Running

Python 3.13 with `requirements.txt`. The sensitivity analysis (`r3_honest*.py`) needs the `honestdid` package in a separate environment; point `HONEST_PY` to its Python. `s05_ml.py` uses a GPU by default; set `XGB_DEVICE=cpu` otherwise.

1. Service keys: get your own keys for the public data portal (building register, building energy) and the address-search service, and put them in `~/.config/gr-energy/datagokr.env` as `DATA_GO_KR_KEY=...` and `JUSO_KEY=...`. Placeholder values are enough for steps 3–4, which make no request.
2. Collect (writes `data/`):
   ```bash
   python -I src/s01_gr_sites.py 2021,2022,2023,2024,2025
   python -I src/s02_link.py 2021,2022,2023,2024,2025
   ENERGY_LATEST=202510 python -I src/s03_energy.py 0,1,5,2,4,3
   ENERGY_PIDS_FILE=manifests/d25_health_first.csv ENERGY_CARRIERS=elec ENERGY_LATEST=202510 python -I src/s03_energy.py 0,1,5,2,4,3,6
   python -I src/s07_bulk.py download && python -I src/s07_bulk.py extract
   ENERGY_LATEST=202510 python -I src/s03_energy.py 0,1,5,4,2,3 --offline
   ```
   The energy service allows about 10,000 calls per operation and day, so `s03_energy.py` is resumable and is repeated until complete. A later rebuild can differ if the services revise their data; `manifests/` records what was collected.
3. Analyse: `bash run_all.sh` (about 3 hours).
4. Without the data, `paper/make_figs_ep.py` redraws the figures and `paper/make_appD.py` recreates Table D.1 from `results/` and writes values for the other Appendix D tables in an earlier layout. The values of Tables D.3–D.4 that the script does not write are in `r3_es_variants.csv`, `r4_analyses.json`, `r4b_analyses.json` and `r4d_analyses.json`; Supplementary material S1 (`paper/Supplementary_material_S1.pdf`, section S1.5) lists the file behind each table.

## Data

Project records, building-register records and building-energy records are public but are retrieved with the user's own service key under the portal's terms, so they are not redistributed. `results/` holds aggregate files only; `results/crosswalk_project_parcel_register.csv` links the project records of these public buildings to parcels and register records.
