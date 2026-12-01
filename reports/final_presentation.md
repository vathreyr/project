---
marp: true
paginate: true
theme: default
size: 16:9
---

# Goodput-Aware Adaptive Speculative Decoding for Batched LLM Serving

Vaishnavi Athrey Ramesh and Aritra Raychaudhuri, Carnegie Mellon University

CMU 11-868 LLM Systems, Final Presentation

vLLM 0.11.0 · Qwen3-8B on A100 · Qwen2.5-7B on V100 · n-gram and EAGLE-3

<!--
Speculative decoding has one knob, gamma, that serving systems set once at startup. We ask whether it should change with load, test that on real hardware with a held-out evaluation, and find out which part of the obvious cost model is wrong.
-->

---

## The problem

- A drafter proposes `γ` tokens; the target verifies them in one pass
- Low load: decode is memory bound, extra verification is nearly free
- High load: rejected positions waste compute and add latency
- vLLM fixes `γ` at engine construction
- Closest prior work: SmartSpec (Liu et al., 2024) also picks `γ` from goodput. We reproduce and extend that idea; we did not re-implement it

<!--
Be upfront that this is a reproduction and extension of SmartSpec's premise. What we add is a calibrated cost model, an ablation of where it fails, and a held-out evaluation on two drafters.
-->

---

## Research questions

- **RQ1** Does the best `γ` move with load on real hardware?
- **RQ2** Can a controller using only engine-visible signals pick `γ` on data it was not fit to?
- **RQ3** When the cost model is wrong, which part is wrong?
- **RQ4** Does it change request goodput under a TPOT SLO?

---

## Method

- Roofline cost: `t_macro(B,γ) = t_mem + t_flop·B·(γ+1) + draft cost`
- Expected tokens: geometric `(1−α^(γ+1))/(1−α)` or measured per-position
- Controller: `γ* = argmax E[tokens] / t_macro`
- Policies: static `γ`, cm-geometric (midterm), cm-corrected (bias-fixed α), cm-positional (+ fitted overhead), model-free feedback learner
- Held-out protocol: Alpaca prompts in two disjoint splits. Fit on A, score on B. Metric: worst-case throughput shortfall vs per-load oracle

<!--
The held-out protocol matters. Our pre-midterm notebook scored a learner on the same grid it learned from, which made 0 percent shortfall automatic. Everything in this talk is fit on split A and scored on split B.
-->

---

## Setup

| | A100 study (new) | V100 study (midterm) |
|---|---|---|
| Model | Qwen3-8B, bf16 | Qwen2.5-7B, fp16 |
| Drafters | EAGLE-3, n-gram | n-gram |
| Engine | CUDA graphs | eager |
| Prompts | Alpaca, 2 disjoint splits | 6 synthetic |
| Runs per cell | 4 | 1 |
| Grid | γ 0–4, batch 1–64 | γ 0–6, batch 1–64 |

Calibration (A100): t_mem 14.0 ms, t_flop 0.063 ms/token, R² 0.998

---

## RQ1: speculation's value collapses with load

![](../results_final/fig_rel_pair.png)

<!--
EAGLE-3: +62 percent at batch 1, +5 percent at batch 64, and gamma 4 becomes a 12 percent loss. n-gram: helps only at batch 1 to 4, then every gamma loses, up to 16 percent at batch 64. The optimum moves for both, by different amounts.
-->

---

## RQ2: held-out policy comparison

![](../results_final/fig_shortfall.png)

<!--
n-gram: every fixed policy, including speculation off, is 10 to 17 percent short at some load. Only the adaptive policies, cm-positional at 2.8 and feedback at 2.0, reach the 2.0 percent ceiling. EAGLE-3: static gamma 2 is within noise of the ceiling, and cm-positional finds gamma 2 by itself.
-->

---

## RQ2 in numbers (worst-case shortfall, %)

| Policy | EAGLE-3 | n-gram |
|---|---|---|
| no-spec | 38.5 | 10.1 |
| best static γ | 1.5 (γ=2) | 15.7 (γ=2) |
| cm-geometric (midterm) | 8.6 | 16.6 |
| cm-positional | 1.5 | 2.8 |
| feedback | 8.6 | 2.0 |
| ceiling (split-A oracle) | 1.4 | 2.0 |

<!--
No single static gamma works for both drafters. The cost-model controller with overhead is the only policy near the ceiling on both. The feedback learner is noisy at batch 1 on EAGLE because acceptance varies by prompt there and it had 4 samples per arm.
-->

---

## RQ3: the missing term is speculation overhead

- Ablation, one change at a time (worst-case %, EAGLE-3 / n-gram):
  - positional acceptance, no overhead: 8.6 / 15.8
  - corrected geometric + overhead: 1.7 / 1.5
- Fitted overhead (split A): EAGLE-3 1.6 ms + 2.4 ms per draft token; n-gram 6.3 ms + 3.9 ms per token
- The roofline model priced n-gram drafting at zero. It costs up to 45% of a decode step, so it cannot pay at high load

<!--
This is our main analytical finding. The acceptance model barely matters once overhead is in the model. The midterm's estimator correction alone does not help, because it fixes an input to a model whose structure is wrong.
-->

---

## RQ4: serving goodput under a TPOT SLO

![](../results_final/fig_serving.png)

- No speculation never gets TPOT below 14.6 ms, so it has zero goodput at SLOs ≤ 14 ms
- Best γ depends on load and SLO: 12 ms SLO → γ=2 at 8–12 req/s, γ=3 at 16; 16 ms SLO at 16 req/s → γ=1 (tighter tail)

---

## What we got wrong earlier

- Pre-midterm notebook: EAGLE-3 +110% / +68%, n-gram helps everywhere, feedback 0.0%
- Rerun: +62% / +5%, n-gram −16% at batch 64, feedback 2.0–8.6%
- Serving client counted stream chunks, not tokens (fixed)
- Causes: eager mode doubled the step floor (26.8 vs 14.0 ms); repetitive synthetic prompts inflated n-gram acceptance; the learner was scored on its own training data

<!--
Also: our first serving run counted stream chunks as tokens, which made speculation look slower than no-spec. Counting tokens fixed it.
We think this slide is worth showing. Eager mode makes speculation look better because it amortizes launch overhead, not memory traffic. Synthetic repetitive prompts flatter prompt lookup.
-->

---

## Limitations

- Adaptation is a per-load schedule chosen from measurements, not per-step control inside vLLM (`num_speculative_tokens` is fixed at engine build; proposer patch did not land)
- Serving "adaptive" row is reconstructed from static-γ servers
- No SmartSpec head-to-head
- One model per GPU, greedy decoding, Alpaca prompts

---

## Conclusion

- The best `γ` moves with load for both drafters; for n-gram it flips from γ=4 to off
- A roofline controller fails because it omits per-step speculation overhead; adding a 2-parameter fitted term brings it within noise of the ceiling on both drafters
- Model-free feedback is a good fallback where measurements are stable
- Under a TPOT SLO the best γ also depends on the SLO, because longer γ lowers median TPOT but widens the tail
- Evaluate on held-out data, with CUDA graphs on, counting tokens, or the gains are inflated

**Questions?**

---

## Backup: reproducibility

- Simulation: `python run_experiments.py`
- A100: `python hw/final_runs.py all` then `python analysis_final.py`
- Data: `results_final/` (grids, calibration, serving TPOTs, summary.json)
- V100: `hw/step1`–`step6`, data in `results_hw/`
