# Serving data provenance

`serve_eagle_summary.csv` (used by `analysis_final.py`, report Table 3, Figure 3)
was computed on the Colab A100 VM on 2026-12-01 from the raw per-request file
`serve_eagle.csv` written by `hw/final_runs.py serve`. The aggregation used the
same formulas that are now in `hw/aggregate_serving.py`: TPOT percentiles in ms
and goodput = (requests with TPOT <= SLO) / wall-clock seconds.

**Not retained:** the raw per-request `serve_eagle.csv` and the
`serverlog_eagle_g*.txt` files. The Colab VM was recycled before they were
copied out. A rerun on 2026-12-02 was not possible: Colab allocated an L4
instead of an A100, and L4 numbers would not be comparable, so the run was
cancelled.

**Client used for this run:** TPOT = (t_last - t_first) / (n_tokens - 1), with
n_tokens from the server's usage record. That client fell back to counting
stream chunks if a usage record was missing. Evidence the fallback was not
triggered: total output tokens at 2 req/s are 38,321 for gamma = 0, 1, 2 and 3.
With speculation each step emits 1.7-2.4 tokens on average (measured acceptance
length), so chunk counting would
have produced much lower totals for gamma >= 1.

**Current client:** `hw/final_runs.py` now marks a response without a usage
record as failed (no fallback), and the raw file also records per-request token
and chunk counts. `hw/aggregate_serving.py` converts the raw file to the summary.

An earlier serving run that counted chunks as tokens was discarded and is not used.
