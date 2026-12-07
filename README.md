# Adaptive Speculative Decoding — simulation + hardware

Two parts: (1) a CPU **simulation study** that designs the adaptive controller,
and (2) a **hardware study** (`hw/`) that runs it through real vLLM speculative
decoding on a PSC V100 and reports measured results in `results_hw/FINDINGS.md`.
The hardware path reuses the simulator's controller/cost-model objects
unchanged, so the two stay consistent.

## Files
- `cost_model.py` — roofline-style latency model for a propose+verify step.
  Constants are illustrative, to be calibrated against real vLLM microbenchmarks.
- `controller.py` — the policies under study: static-γ, no-spec, the
  **AdaptiveController** (EWMA acceptance + cost-model-driven γ choice), and an
  oracle upper bound.
- `simulator.py` — discrete-event server: Poisson arrivals, continuous
  batching, heterogeneous/drifting acceptance, TPOT/goodput measurement.
- `run_experiments.py` — reproduces E1 (load-vs-best-γ), E2 (policy sweep),
  E3 (acceptance drift). Writes CSVs + PNGs to `results/`.
- `vllm_integration.py` — how the controller connects to real vLLM V1
  spec-decode: Tier 1 (batch→γ schedule, implemented) and Tier 2 (online
  proposer patch, stretch).
- `hw/` — the hardware study run on PSC (V100, vLLM 0.11.0, fp16, Triton
  backend, Qwen2.5-7B, n-gram spec decode):
  - `setup_psc.sh`, `check_env.py`, `step1_smoke.py` — env install + probe + smoke test
  - `step2_baseline.py` — fixed-γ acceptance/throughput logging
  - `step3_calibrate.py` — fits `cost_model` constants from real decode microbenchmarks
  - `step4_grid.py` — measured (γ × batch) throughput/acceptance grid
  - `step5_policies.py` — no-spec / static / adaptive / adaptive+off / oracle comparison + plots
  - `step6_findings.py` — generates `results_hw/FINDINGS.md` from the measured CSVs

## Reproduce
```bash
python3 -m venv .venv && .venv/bin/pip install numpy matplotlib
cd project && ../.venv/bin/python run_experiments.py
```

## Final results (see `reports/final_report.pdf`; full tables in `results_final/RESULTS_TABLES.md`)

**Headline: the roofline controller was missing speculation overhead.** Policies
are fit on one Alpaca prompt split and scored on a disjoint one, in both
directions. Adding a 2-parameter per-step overhead term, *inferred from
fit-split throughput*, cuts the bias-corrected controller's worst-case
throughput shortfall from 15.7% to 1.5% (n-gram) and 8.6% to 1.7% (EAGLE-3);
swapped splits: 16.6% to 3.7% and 10.0% to 2.9%. Changing the acceptance model
instead changes nothing. The overhead is not timed per component.

**A100, Qwen3-8B, vLLM 0.11.0, CUDA graphs:** EAGLE-3 gains +62% at batch 1 and
+5% at batch 64; n-gram +14% at batch 1, -16% at batch 64. For n-gram every
fixed setting, including no speculation, is at least 10.1% short at some load.

**Feedback learner (model-free): not reliable at this sample size.** It
resamples the two measured runs per (batch, gamma) cell. Seed 0 gives 2.0% on
n-gram A->B, but over 100 replay seeds the median is 10.1% (range 1.1-10.1%),
and every seed gives 9.8% B->A.

**Reference policy** (fit-split argmax applied to the test split) is a
baseline, not an upper bound: the overhead-aware controller beats it on n-gram
(1.5% vs 2.0% A->B, 3.7% vs 9.8% B->A).

**Serving (EAGLE-3, four fixed-gamma servers):** no-spec had zero measured
goodput at every tested TPOT SLO of 14 ms or tighter; the goodput-optimal gamma
depends on load and SLO. See `results_final/SERVING_PROVENANCE.md`.

**Simulation (5 seeds):** adaptive matches static gamma 1 within noise under
saturation; it does not beat it.

**Superseded:** the pre-midterm A100 notebook (`psd_hw.py`,
`colab_feedback_cell.py`) ran in eager mode on 6 synthetic prompts and scored
the feedback learner on its own training grid. Its numbers are not used.

## Reproduce the A100 study
```bash
pip install vllm==0.11.0 transformers==4.57.1   # A100 runs; the V100 runs used 4.57.6 (hw/setup_psc.sh)
python hw/final_runs.py all          # calibration, grids, serving sweep (~1.5 h on A100-40GB)
python hw/aggregate_serving.py results_final/serve_eagle.csv results_final/serve_eagle_summary.csv
python analysis_final.py             # held-out evaluation (both directions), figures, summary.json
python analysis_robustness.py        # bootstrap CIs, batch extrapolation, V100 + batch-scaled overhead
python sim_adaptive_serving.py       # end-to-end adaptive serving in the calibrated simulator (CPU)
```

`sim_adaptive_serving.py` is a CPU-only end-to-end serving experiment: it puts
the measured A100 n-gram per-step overhead into the simulator's true timing and
compares the overhead-aware online controller against a SmartSpec-style
roofline-belief controller, static γ, and a per-step oracle (Section 6.4). The
overhead-aware controller tracks the oracle (within 0.0% goodput); the
roofline-belief controller over-speculates and is up to 11.4% short. It is a
simulation, not a GPU run and not the authors' SmartSpec/TurboSpec code.

### What reproduces, and from what
All **throughput** analyses reproduce offline from the retained per-(split, γ,
batch) grids (`results_final/grid_*.csv`, `results_hw/step4_grid.csv`):
`analysis_final.py` and `analysis_robustness.py` regenerate every table, figure,
bootstrap CI and the exploratory batch-scaled overhead result from those files
alone, no GPU needed. The **serving** results, however, reproduce only from the
retained *aggregate* `results_final/serve_eagle_summary.csv`; the raw
per-request serving log was not retained (Section 5.5), so reproducing the
serving sweep from scratch requires collecting new GPU measurements with
`hw/final_runs.py`.

## Remaining work
- Per-step gamma inside the vLLM proposer (Tier 2 in `vllm_integration.py`).
- Direct SmartSpec comparison on the same traces.
