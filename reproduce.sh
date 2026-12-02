#!/usr/bin/env bash
# Reproduce every number and figure in the final report from the shipped data.
# CPU only, ~1 minute. GPU measurement steps are listed at the bottom.
set -euo pipefail
cd "$(dirname "$0")"

python3 -m pytest tests/ -q                  # cost model, estimator, overhead fit, headline guard
python3 run_experiments.py                   # simulation E1-E3  -> results/
python3 analysis_final.py                    # held-out evaluation, both directions -> results_final/
python3 analysis_robustness.py               # bootstrap CIs, batch extrapolation, V100 check
python3 reports/poster_figs.py               # poster-scale figures
echo "done: see results_final/summary.json, results_final/robustness.json, results_final/RESULTS_TABLES.md"

# GPU steps (A100-40GB, vLLM 0.11.0, transformers 4.57.1), ~1.5 h:
#   python hw/final_runs.py all
#   python hw/aggregate_serving.py results_final/serve_eagle.csv results_final/serve_eagle_summary.csv
