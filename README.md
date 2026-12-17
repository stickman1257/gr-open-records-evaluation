# Building retrofit data pipeline and analysis

This repository provides code and selected results for the evaluation of South Korea's Green Remodeling programme. The scripts link project, register and monthly energy records and estimate changes in energy use.

## Public files

The [submission snapshot](https://github.com/stickman1257/gr-open-records-evaluation/tree/energy-policy-submission-20261214-rev01) preserves the files cited in the paper.

- The [analysis plan summary](plan/analysis_plan.md) explains how the design changed. The [original plan](https://github.com/stickman1257/gr-open-records-evaluation/blob/5aa36c5a8817c859f1319f37c05973018f56c26b/plan/analysis_plan.md) matches the SHA-256 checksum in Supplementary material S1.1.
- The [collection manifest](manifests/electricity_archives_202311_202510.csv) records filenames, sizes and checksums for 24 monthly electricity archives from November 2023 to October 2025.
- The [results directory](results/) contains 44 files of aggregate statistics and benchmark results for the final panel. The files can be read without retrieving any source records. The [checksum list](SHA256SUMS) covers the summary, the manifest and every published result file.
- The [source code](src/) and the instructions below describe collection and analysis. Raw records, project-level collection logs, sampling lists, the project–parcel–register crosswalk, building-level measurements and individual building changes are excluded. Retrieving source data requires personal service credentials. Providers may revise historical data.

## Checks on the reported values

The main event study in [r3_analysis.py](src/r3_analysis.py) uses up to 36 months before work starts and 24 months after completion. Available history can extend further. The first-year estimate for health posts is a conditional change relative to comparison buildings.

For **Table D.1**, rejection rates use the first 100 replications except for the event study, which uses 500. The [event-study file](results/x09_es_benchmark_reps.csv) has one row for each replication and injected effect. It contains 500 rows at zero and 500 at −10%, with 36 and 172 rejections, respectively. The joint pre-trend test rejected in 370 of 500 draws. The two effect scenarios use the same draws. The number of tested leads was not saved for each draw, and the reliability of the joint test in these samples was not assessed. The cause of the high rejection rate is unresolved.

For imputation with degree-day slopes, the row `mvi` of [v6_benchmark_table.csv](results/v6_benchmark_table.csv) gives the log bias and Monte Carlo standard error. The upper percentage limit is `100 × expm1(bias_log + 1.96 × mc_se)`, or −0.0346801%. Table D.1 shows −0.03% to avoid rounding the endpoint to zero.

For **Section 4.2**, the 10–12% apparent savings refer to degree-day baselines for health posts that met the fit criteria. In [the fit split](results/x08b_fit_split_summary.csv), select `use = 보건` and `pass_ = True`. The mean changes are −12.157% and −10.117% at the 15% and 20% thresholds, respectively.

For **Figure 4(b)**, [the bin counts](results/r3_fig4b_bins.csv) cover 310 buildings. They were recovered from the original vector plot, with the two tail counts inferred from archived totals. The plot merges the first and last rows with their neighbouring intervals. The public code computes the bins directly when local building-level inputs are available.

For **Table D.6**, select `spec = imputation_health_only` and `carrier = elec` in [G7_imputation.json](results/G7_imputation.json). The `season` field contains the three seasonal estimates and confidence intervals as fractions. Multiply by 100 for percentage changes. Missing numeric values in this public JSON file are encoded as `null`.

## Tables and figures

Each link below points to an analysis script or a published result. A script may generate inputs to an archived summary rather than the final file itself. In particular, `x08_ep_v3.py` produces the inputs to the two `x08_ep` summaries. Some diagnostic scripts require additional local inputs listed under **Run analyses**. The implementation checks in Appendix C and the earlier panels described in S1.3 are retained by the authors.

| Item | Analysis code | Public results |
|---|---|---|
| Fig. 1 | [a_attrition.py](src/a_attrition.py) | [a_attrition.csv](results/a_attrition.csv) |
| Table 1 | [a_analysed_vs_all.py](src/a_analysed_vs_all.py) | [a_analysed_vs_all.csv](results/a_analysed_vs_all.csv) |
|  | [ep_aggregates.py](src/ep_aggregates.py) | [ep_use_grade_counts.csv](results/ep_use_grade_counts.csv) |
| Table 2 | [a_balance_within.py](src/a_balance_within.py) | [a_balance_within.csv](results/a_balance_within.csv) |
|  | [v3_balance.py](src/v3_balance.py) | [v3_smd.csv](results/v3_smd.csv)<br>[v3_table.csv](results/v3_table.csv) |
|  | [a_cohort_split.py](src/a_cohort_split.py) | [a_cohort_split.json](results/a_cohort_split.json) |
| Table 3 | [r3_analysis.py](src/r3_analysis.py) | [r3_main.json](results/r3_main.json) |
|  | [s04_analysis.py](src/s04_analysis.py) | [G7_imputation.csv](results/G7_imputation.csv)<br>[G7_imputation.json](results/G7_imputation.json) |
|  | [a_gas_daycare.py](src/a_gas_daycare.py) | [a_gas_heated_daycares.json](results/a_gas_heated_daycares.json) |
| Fig. 2, Table D.1 | [r3_benchmark.py](src/r3_benchmark.py) | [r3_benchmark_summary.csv](results/r3_benchmark_summary.csv) |
|  | [v6_benchmark_table.py](src/v6_benchmark_table.py) | [v6_benchmark_table.csv](results/v6_benchmark_table.csv) |
|  | [x09_es_benchmark.py](src/x09_es_benchmark.py) | [x09_es_benchmark_summary.json](results/x09_es_benchmark_summary.json)<br>[x09_es_benchmark_reps.csv](results/x09_es_benchmark_reps.csv) |
| Section 4.2 (fit criterion) | [x08_ep_v3.py](src/x08_ep_v3.py) | [x08_ep_summary.csv](results/x08_ep_summary.csv)<br>[x08_ep_ashrae_summary.csv](results/x08_ep_ashrae_summary.csv) |
|  | [x08b_fit_split.py](src/x08b_fit_split.py) | [x08b_fit_split_summary.csv](results/x08b_fit_split_summary.csv) |
| Fig. 3 | [r3_descriptive.py](src/r3_descriptive.py) | [r3_calendar_profile.csv](results/r3_calendar_profile.csv) |
| Fig. 4(a) | [r3_analysis.py](src/r3_analysis.py) | [r3_event_long.csv](results/r3_event_long.csv) |
| Fig. 4(b) | [r3_analysis.py](src/r3_analysis.py) | [r3_fig4b_bins.csv](results/r3_fig4b_bins.csv)<br>[r3_main.json](results/r3_main.json) |
|  | [r4d_analyses.py](src/r4d_analyses.py) | [r4d_analyses.json](results/r4d_analyses.json) |
| Table 4 | [r3_analysis.py](src/r3_analysis.py) | [r3_main.json](results/r3_main.json) |
|  | [r3_honest.py](src/r3_honest.py) | [r3_honestdid.csv](results/r3_honestdid.csv)<br>[r3_honestdid_sd.csv](results/r3_honestdid_sd.csv) |
|  | [r3_balance.py](src/r3_balance.py) | [r3_balance.json](results/r3_balance.json) |
|  | [r3_descriptive.py](src/r3_descriptive.py) | [r3_descriptive.json](results/r3_descriptive.json) |
|  | [r3_benchmark.py](src/r3_benchmark.py) | [r3_benchmark.json](results/r3_benchmark.json) |
|  | [a_r5_pretrend.py](src/a_r5_pretrend.py) | [a_r5_pretrend_att.csv](results/a_r5_pretrend_att.csv) |
|  | [v3_balance.py](src/v3_balance.py) | [v3_table.csv](results/v3_table.csv) |
|  | [a_robust_imp.py](src/a_robust_imp.py) | [a_robust_imp.csv](results/a_robust_imp.csv) |
|  | [a_r5_placebo.py](src/a_r5_placebo.py) | [a_r5_placebo.csv](results/a_r5_placebo.csv) |
|  | [v5_mislink_sensitivity.py](src/v5_mislink_sensitivity.py) | [v5_mislink_sim.csv](results/v5_mislink_sim.csv) |
|  | [r3_es_variants.py](src/r3_es_variants.py) | [r3_es_variants.csv](results/r3_es_variants.csv) |
|  | [r4b_analyses.py](src/r4b_analyses.py) | [r4b_analyses.json](results/r4b_analyses.json) |
|  | [r4c_analyses.py](src/r4c_analyses.py) | [r4c_mislink_es_summary.csv](results/r4c_mislink_es_summary.csv) |
|  | [r4d_analyses.py](src/r4d_analyses.py) | [r4d_analyses.json](results/r4d_analyses.json) |
| Fig. 5 | [r3_honest.py](src/r3_honest.py) | [r3_honestdid.csv](results/r3_honestdid.csv) |
| Table 5 | Synthesis of the preceding findings | No separate result file |
| Table 6 | Policy requirements from Sections 5.1–5.4 | No separate result file |
| Table D.2 | [s04_analysis.py](src/s04_analysis.py) | [G7_imputation.json](results/G7_imputation.json)<br>[G2_did.csv](results/G2_did.csv) |
|  | [a_robust_imp.py](src/a_robust_imp.py) | [a_robust_imp.csv](results/a_robust_imp.csv) |
|  | [a_jump_pre.py](src/a_jump_pre.py) | [a_jump_pre.csv](results/a_jump_pre.csv) |
| Table D.3 | [r3_es_variants.py](src/r3_es_variants.py) | [r3_es_variants.csv](results/r3_es_variants.csv) |
|  | [r3_analysis.py](src/r3_analysis.py) | [r3_main.json](results/r3_main.json) |
|  | [a_robust_imp.py](src/a_robust_imp.py) | [a_robust_imp.csv](results/a_robust_imp.csv) |
|  | [a_cohort_split.py](src/a_cohort_split.py) | [a_cohort_split.csv](results/a_cohort_split.csv) |
|  | [v3_balance.py](src/v3_balance.py) | [v3_table.csv](results/v3_table.csv) |
|  | [a_r6_did_real.py](src/a_r6_did_real.py) | [a_r6_did_real.csv](results/a_r6_did_real.csv) |
|  | [a_r6_mvi.py](src/a_r6_mvi.py) | [a_r6_mvi_att.csv](results/a_r6_mvi_att.csv) |
|  | [v5_mislink_sensitivity.py](src/v5_mislink_sensitivity.py) | [v5_mislink_sim.csv](results/v5_mislink_sim.csv) |
|  | [r3_honest_sd_fine.py](src/r3_honest_sd_fine.py) | [r3_honestdid_sd_fine.csv](results/r3_honestdid_sd_fine.csv) |
|  | [r3_balance.py](src/r3_balance.py) | [r3_balance.json](results/r3_balance.json) |
|  | [r3_benchmark.py](src/r3_benchmark.py) | [r3_benchmark.json](results/r3_benchmark.json) |
|  | [a_r5_pretrend.py](src/a_r5_pretrend.py) | [a_r5_pretrend_att.csv](results/a_r5_pretrend_att.csv) |
|  | [a_r5_placebo.py](src/a_r5_placebo.py) | [a_r5_placebo.csv](results/a_r5_placebo.csv) |
|  | [s04_analysis.py](src/s04_analysis.py) | [G7_imputation.json](results/G7_imputation.json) |
| Table D.4 | [r4_analyses.py](src/r4_analyses.py) | [r4_analyses.json](results/r4_analyses.json) |
|  | [r4b_analyses.py](src/r4b_analyses.py) | [r4b_analyses.json](results/r4b_analyses.json) |
|  | [r4d_analyses.py](src/r4d_analyses.py) | [r4d_analyses.json](results/r4d_analyses.json) |
| Table D.5 | [r3_benchmark.py](src/r3_benchmark.py) | Benchmark draws used for the half-year summary |
|  | [x08c_ownhist_by_start.py](src/x08c_ownhist_by_start.py) | [x08c_ownhist_by_start_summary.csv](results/x08c_ownhist_by_start_summary.csv) |
| Table D.6 | [s04_analysis.py](src/s04_analysis.py) | [G7_imputation.json](results/G7_imputation.json) |
| Table D.7 | [a_keei_compare.py](src/a_keei_compare.py) | [a_keei_compare.csv](results/a_keei_compare.csv) |
| Appendix D, selection years | [r3_byyear.py](src/r3_byyear.py) | [r3_calendar_by_selection_year.csv](results/r3_calendar_by_selection_year.csv) |

## Setup

Use Python 3.13 in a virtual environment. Run the commands from the repository root.

```bash
python -m pip install -r requirements.txt
mkdir -p data/raw/gr_sites
```

Set `DATA_GO_KR_KEY` for the building register and energy services and `JUSO_KEY` for address search. The scripts also accept one `KEY=value` per line in `~/.config/gr-energy/datagokr.env`. Keep keys outside the repository.

## Collect records

Save the Green Remodeling public project locator page, including the embedded project list, as `data/raw/gr_sites/g_int4000_YYYYMMDD.html`. Use the retrieval date for YYYYMMDD. The first script selects the latest matching file and caches the individual project pages.

```bash
python -I src/s01_gr_sites.py 2021,2022,2023,2024,2025
python -I src/s02_link.py 2021,2022,2023,2024,2025
ENERGY_LATEST=202510 python -I src/s03_energy.py 0,1,5,2,4,3
python -I src/s07_bulk.py download
python -I src/s07_bulk.py extract
ENERGY_LATEST=202510 python -I src/s03_energy.py 0,1,5,4,2,3 --offline
python -I src/s08_weather.py
```

The energy client reuses cached responses. If a quota stops collection, repeat the online step after the quota resets. For extra electricity months on a subset of projects, run the following command before the offline step. Supply a local CSV with a `pid` column containing identifiers in `year_seq` format.

```bash
ENERGY_PIDS_FILE=data/project_ids.csv ENERGY_CARRIERS=elec ENERGY_LATEST=202510 python -I src/s03_energy.py 0,1,5,2,4,3,6
```

Bulk archives go to `~/data/gr_bulk/raw`. Weather observations come from Open-Meteo and are aggregated to monthly degree days by region. Check local coverage before running estimates.

## Run analyses

```bash
XGB_DEVICE=cpu bash run_all.sh
```

The runner uses the active Python interpreter. Omit `XGB_DEVICE=cpu` to use the default CUDA setting. For sensitivity bounds, install `honestdid` in a compatible environment and set `HONEST_PY` to its Python executable. The historical coverage check can contact the energy service.

The scripts build a panel, estimate changes with imputation and stacked difference-in-differences, fit counterfactual baselines and run placebo benchmarks, linkage audits and sensitivity checks. The runner reports skipped diagnostics when separate inputs are missing.

| Optional diagnostic | Local input under `results/` |
|---|---|
| Placebo precision | `a_placebo_summary.json`, `a_precision.json` |
| Pre-trend comparison | `a_imp_event.csv` |
| Linkage audit and mislink sensitivity | `a_signature_eval.csv` and `a_signature_eval.json`, respectively |
| Extended benchmark comparison | `a_r6_benchmark_reps.csv` |
| Leave-one-out range | `a_influence.json` |

Use a separate working copy for local runs. The analysis scripts can overwrite filenames in `results/`. Git tracks the selected files listed above and ignores newly generated local data, manifests and outputs. Keep site identifiers, parcel links and meter readings private.
