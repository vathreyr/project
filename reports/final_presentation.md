---
marp: true
paginate: true
theme: default
size: 16:9
---

# Goodput-Aware Adaptive Speculative Decoding for Batched LLM Serving

Vaishnavi Athrey Ramesh and Aritra Raychaudhuri, Carnegie Mellon University

CMU 11-868 LLM Systems, Final Presentation

vLLM 0.11.0 · Qwen3-8B on A100 · n-gram and EAGLE-3

<!--
One knob, gamma, that serving systems set once at startup. We show which part of the obvious cost model for choosing it is wrong, and fix it.
-->

---

## The problem

- A drafter proposes `γ` tokens; the target verifies them in one pass
- Low load: verification is nearly free. High load: rejected positions waste compute
- vLLM fixes `γ` at engine construction
- Prior work: SmartSpec, revised as TurboSpec (Liu et al.), tunes speculation from predicted goodput in a closed loop. We reproduce and extend the premise; we did not re-implement either

---

## Main result: the controller was missing speculation overhead

![](../results_final/fig_ablation.png)

- Changing the acceptance model (grey) does nothing
- Adding a 2-parameter overhead term inferred from fit-split throughput (blue): 15.7% → 1.5% (n-gram), 8.6% → 1.7% (EAGLE-3); holds with splits swapped

<!--
This is the headline. We change one component at a time and score on a held-out prompt split, in both directions. The overhead is inferred from throughput, not timed per component.
-->

---

## Method

- Roofline: `t_roof(B,γ) = t_mem + t_flop·B·(γ+1)`, drafter assumed free
- Inferred overhead: fit `step_obs − t_roof ≈ c_base + c0·[γ>0] + c1·γ` on the fit split only
- `γ* = argmax E[γ] / t_macro(B,γ)`
- Held-out protocol: 2 disjoint Alpaca splits, fit on one, score on the other, both directions. Metric: worst-case throughput shortfall vs the test split's best `γ` per batch

---

## RQ1: speculation's value collapses with load

![](../results_final/fig_rel_pair.png)

<!--
EAGLE-3: +62 percent at batch 1, +5 percent at batch 64; gamma 4 becomes a 12 percent loss. n-gram: helps only at batch 1 to 4, loses up to 16 percent at batch 64.
-->

---

## RQ2: held-out worst-case shortfall (%)

| Policy | EAGLE-3 A→B / B→A | n-gram A→B / B→A |
|---|---|---|
| best fixed (incl. no-spec) | 1.5 / 2.6 | 10.1 / 16.3 |
| roofline, corrected α | 8.6 / 10.0 | 15.7 / 16.6 |
| corrected α + overhead | 1.7 / 2.9 | 1.5 / 3.7 |
| feedback, median of 100 seeds | 1.4 / 2.5 | 10.1 / 9.8 |
| reference (fit-split argmax) | 1.4 / 2.5 | 2.0 / 9.8 |

<!--
n-gram: no fixed setting works, including turning speculation off at 10.1 percent. The overhead-aware controller is under 4 percent in both directions and beats the reference policy, which is not an upper bound. The feedback learner looked good at seed 0 (2.0) but its median over 100 replay seeds is 10.1 percent: it resamples only two measured runs per batch and gamma. EAGLE-3: static gamma 2 is fine; the controller finds it.
-->

---

## How robust is the overhead result?

- Stable across splits: EAGLE-3 1.6 + 2.4·γ / 1.9 + 2.2·γ ms; n-gram 6.3 + 3.9·γ / 6.9 + 3.0·γ ms
- Bootstrap (2,000 resamples of runs): overhead beats no-overhead in 100% / 100% / 100% / 91% of cases; exact shortfall values are noisy (2 runs per cell)
- Fit on batch ≤ 16, n-gram controller picks perfectly at batch 32–64 (0.0% vs 15.7%)
- V100: constant term fails (overhead grows with batch); a batch-scaled term fixes it (5.9% vs 14.0% best fixed), exploratory
- Inferred from throughput; drafter, proposer and synchronization not timed separately

---

## RQ4: serving goodput under a TPOT SLO

![](../results_final/fig_serving.png)

- No-spec: zero measured goodput at every tested SLO ≤ 14 ms
- Best γ depends on load and SLO: 12 ms SLO → γ=2 at 8–12 req/s, γ=3 at 16; 16 ms SLO at 16 req/s → γ=1 (tighter tail)

---

## Corrections to our own earlier results

- Pre-midterm notebook: EAGLE-3 +110% / +68%, n-gram helps everywhere, feedback 0.0%
- Rerun: +62% / +5%, n-gram −16% at batch 64, feedback seed-sensitive
- Causes: eager mode (26.8 vs 14.0 ms step floor), repetitive synthetic prompts, learner scored on its own training data
- First serving run counted stream chunks as tokens (fixed; missing usage now fails loudly)

---

## Limitations

- `γ` chosen per load level offline, not per step inside vLLM (proposer patch did not land)
- Serving study: four fixed-γ servers, no adaptive server
- Overhead inferred, not timed per component
- Raw per-request serving file lost with the Colab VM; summary and aggregation code retained
- No SmartSpec/TurboSpec head-to-head; one model per GPU, greedy decoding

---

## Conclusion

- The best `γ` moves with load; for n-gram it flips from 4 to off
- A roofline controller fails because it omits per-step speculation overhead. Adding an inferred 2-parameter term brings it to 1.5–3.9% held-out shortfall on both drafters, in both directions
- Model-free feedback is not reliable with two runs per cell
- Measure with CUDA graphs on, count tokens not chunks, score on held-out data

**Questions?**

---

## Backup: reproducibility

- Simulation: `python run_experiments.py`
- A100: `python hw/final_runs.py all`, then `python hw/aggregate_serving.py`, then `python analysis_final.py`
- Data and full tables: `results_final/` (`RESULTS_TABLES.md`, `summary.json`)
