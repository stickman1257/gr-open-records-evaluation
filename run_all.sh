#!/usr/bin/env bash
# Run the analyses on locally collected records.
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p results

for input in gr_projects_raw gr_parcels analysis_buildings energy_monthly weather_monthly_sido; do
  if [[ ! -s "data/processed/$input.csv" ]]; then
    printf 'Missing data/processed/%s.csv. Complete collection first.\n' "$input" >&2
    exit 1
  fi
done

run() {
  python -I "src/$1.py"
}

# Some diagnostics compare against separately generated local estimates.
run_with_inputs() {
  local script="$1" input
  shift
  for input in "$@"; do
    if [[ ! -s "results/$input" ]]; then
      printf 'Skipping %s. Missing results/%s.\n' "$script" "$input" >&2
      return 0
    fi
  done
  run "$script"
}

for script in s04_analysis s05_ml s06_benchmark \
              a_analysed_vs_all a_attrition a_balance_within a_baselines_real \
              a_cohort_split a_dedup a_robust_imp a_gas_daycare a_jump_pre \
              a_keei_compare a_program_descriptives a_r6_did_real a_r6_mvi \
              a_support_rule pi_api_probe pi_regrade_all v3_balance ep_aggregates ep_scope; do
  run "$script"
done

run_with_inputs a_r5_placebo a_placebo_summary.json a_precision.json
run_with_inputs a_r5_pretrend a_imp_event.csv
run_with_inputs v5_linkage_audit a_signature_eval.csv
run_with_inputs v5_mislink_sensitivity a_signature_eval.json
run_with_inputs v6_benchmark_table a_r6_benchmark_reps.csv

run r3_analysis
honest_python="${HONEST_PY:-python}"
if "$honest_python" -I -c 'import importlib.util, sys; sys.exit(importlib.util.find_spec("honestdid") is None)'; then
  "$honest_python" -I src/r3_honest.py
  "$honest_python" -I src/r3_honest_sd_fine.py
else
  printf 'Skipping sensitivity bounds. Set HONEST_PY to a Python executable with honestdid installed.\n' >&2
fi

# The calibration and linkage checks consume outputs of x08_ep_v3 and r4e_crosswalk.
for script in r3_es_variants r3_balance r3_benchmark r3_descriptive r3_byyear \
              r4_analyses x08_ep_v3 r4e_crosswalk r4b_analyses r4c_analyses r4d_analyses \
              x08b_fit_split x08c_ownhist_by_start x09_es_benchmark; do
  run "$script"
done
