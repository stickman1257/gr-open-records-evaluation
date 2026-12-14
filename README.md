# Building retrofit data pipeline and analysis

Python scripts for collecting South Korean public building retrofit records, linking addresses to parcels and building registers, and analysing monthly energy use. The repository contains code. Each run stores inputs, checksums and calculated results locally.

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

Keep `data/`, `manifests/` and `results/` local. They may contain site identifiers, parcel links and meter observations. Git ignores these directories.
