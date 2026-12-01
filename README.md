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

## Final results (see `reports/final_report.pdf`)

**Simulation (5 seeds).** The throughput-optimal static gamma falls from 4 at
batch 1 to 1 at batch 64. Under the Poisson goodput sweep the adaptive
controller matches static gamma 1 and the oracle within noise and beats the
longer static settings. It does not beat a well-chosen gamma 1.

**A100, Qwen3-8B, vLLM 0.11.0, CUDA graphs, Alpaca prompts** (`hw/final_runs.py`,
`analysis_final.py`, data in `results_final/`):
- EAGLE-3 gain over no-spec: +62% at batch 1, +5% at batch 64.
  n-gram: +14% at batch 1, -16% at batch 64.
- Held-out evaluation (fit on prompt split A, scored on disjoint split B),
  worst-case shortfall vs per-load optimum: n-gram, every static policy
  10-17%, adaptive policies 2.0-2.8%. EAGLE-3: static gamma 2 and the
  cost-model controller 1.5%.
- Ablation: the pure roofline controller fails because it omits per-step
  speculation overhead. A 2-parameter overhead term fit on split A fixes it.

**V100, Qwen2.5-7B, n-gram** (`hw/step1-6`, `results_hw/`): calibration confirms
memory-bound decode; n-gram +20% at batch 1, -5% at batch 64.

**Superseded:** the pre-midterm A100 notebook (`psd_hw.py`,
`colab_feedback_cell.py`) ran in eager mode on 6 synthetic prompts and scored
the feedback learner on its own training grid. Its numbers are not used.

## Reproduce the A100 study
```bash
pip install vllm==0.11.0 transformers==4.57.1
python hw/final_runs.py all          # calibration, grids, serving sweep (~1.5 h on A100-40GB)
python analysis_final.py             # tables + figures into results_final/
```

## Remaining work
- Per-step gamma inside the vLLM proposer (Tier 2 in `vllm_integration.py`).
- Direct SmartSpec comparison on the same traces.
