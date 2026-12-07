<!--TITLE:Goodput-Aware Adaptive Speculative Decoding for Batched LLM Serving: Final Report-->
<!--AUTHOR:Vaishnavi Athrey Ramesh|Carnegie Mellon University|vathreyr@andrew.cmu.edu ## Aritra Raychaudhuri|Carnegie Mellon University|araychau@andrew.cmu.edu-->

## Abstract

Speculative decoding lets a cheap drafter propose γ tokens that the target model verifies in one pass. vLLM fixes γ at startup, although the best value depends on load. We study how to choose γ with a roofline cost model, a discrete-event simulator, and measurements of n-gram and EAGLE-3 drafting in vLLM 0.11.0 on an A100 (Qwen3-8B) and a V100 (Qwen2.5-7B). Our main finding is about *why* a roofline controller picks γ badly. It ignores the fixed per-step cost of speculating. Adding a two-parameter overhead term, inferred from measured throughput on one prompt split, cuts the bias-corrected controller's held-out worst-case throughput shortfall from 15.7% to 1.5% (n-gram) and from 8.6% to 1.7% (EAGLE-3); with the splits swapped, from 16.6% to 3.7% and from 10.0% to 2.9%. The improvement appears in 78 to 100% of 2,000 paired bootstrap resamples, though the exact shortfall values are noisy, and on a V100 the overhead also grows with batch size. Replacing the acceptance model instead changes almost nothing. On the A100 with CUDA graphs, EAGLE-3 gains 62% at batch 1 and 5% at batch 64, and n-gram goes from +14% to −16%, so for n-gram every fixed setting is at least 10% short at some load. In a Poisson serving sweep, no-spec meets no TPOT SLO of 14 ms or tighter, and the goodput-optimal γ depends on both load and SLO. In a serving simulation calibrated to the A100 overhead, an online overhead-aware controller matches a per-step oracle's goodput while a SmartSpec-style roofline controller over-speculates and is up to 11% short; a hardware adaptive server is future work. A model-free feedback learner is unreliable at this sample size. We also correct our own earlier A100 numbers, which eager-mode execution and synthetic prompts had inflated.

## 1 Introduction

A language model decodes one token per forward pass, and on current GPUs that pass is dominated by memory traffic. Speculative decoding [1, 2] lets a cheap drafter propose γ tokens that the target verifies at once. At small batch, verifying extra positions is nearly free; at large batch the verify pass costs real compute and rejected positions waste it. vLLM [4] nevertheless fixes γ when the engine is built.

We ask four questions. **RQ1:** Does the throughput-optimal γ move with load on real hardware? **RQ2:** Can a controller that sees only engine-visible signals pick γ on data it was not fit to? **RQ3:** When a cost-model controller picks badly, which part of the model is wrong? **RQ4:** What changes when the objective is goodput under a per-token latency (TPOT) SLO?

Contributions, in order of importance:

1. **The missing term is speculation overhead.** A one-change-at-a-time ablation shows that a roofline controller over-speculates because it omits a fixed per-step cost of speculating, not because its acceptance model is wrong. A two-parameter overhead term inferred from split-A throughput brings it within 1.5 to 3.7% of the per-load optimum on held-out data, for both drafters and both split directions (Section 6.1).
2. A held-out evaluation protocol for γ policies (fit on one prompt split, score on a disjoint one, in both directions). It replaces our pre-midterm evaluation, which scored a learner on the data it learned from.
3. A measured study of n-gram and EAGLE-3 in vLLM 0.11.0, batch 1 to 64, with realistic prompts, repeated runs, and per-position acceptance, plus a Poisson serving sweep with token-counted TPOT and goodput at eight SLOs.
4. A roofline cost model calibrated by plain-decode microbenchmarks on two GPUs, and a discrete-event simulator that shares the controller code with the hardware path.

## 2 Related Work

Leviathan et al. [1] and Chen et al. [2] introduced speculative decoding with distribution-preserving rejection sampling and the expected-tokens formula under i.i.d. acceptance, which is our baseline acceptance model. EAGLE [3] and EAGLE-3 [7] train a lightweight drafter on target features; we use a public EAGLE-3 head for Qwen3-8B. Prompt-lookup (n-gram) drafting needs no model. vLLM [4] exposes γ as a static flag. The roofline model [5] motivates our cost model.

The closest prior work is SmartSpec, introduced in the first version of [6], which picks the speculation length per step to maximize goodput using an acceptance estimate and a profiled batch-latency model. Its 2025 revision, TurboSpec [6], is a closed-loop control system that profiles the serving environment and continuously predicts goodput to tune speculation at runtime. Our project reproduces and extends that premise; it is not a new idea. What we add is a controlled ablation of *which modeling term* a simple cost-model controller is missing, a held-out evaluation protocol with both split directions, and a correction of inflated measurements. We do not run the authors' SmartSpec or TurboSpec code and make no claim about their systems; instead we ablate the one modeling term their per-step objective depends on, offline (Section 6.1) and in an end-to-end serving simulation against a SmartSpec-style controller (Section 6.4).

## 3 Methodology

### 3.1 Cost model and acceptance

A target pass over n positions costs `t_target(n) = t_mem + t_flop·n`. For batch B and speculation length γ, the roofline macro step is `t_roof(B, γ) = t_mem + t_flop·B·(γ+1)`, with the drafter assumed free. Under i.i.d. acceptance α, the expected tokens per request per step is `E[γ] = (1 − α^(γ+1)) / (1 − α)`. A controller picks `γ* = argmax E[γ] / t_macro(B, γ)`.

vLLM reports accepted divided by drafted tokens. Because acceptance stops at the first rejection, this fraction is biased low relative to α. We recover a **corrected α** by solving `E[γ; α] = L` for the measured mean acceptance length L. The **positional** alternative drops the geometric assumption and uses the measured L at each γ directly as `E[γ]`.

### 3.2 Inferred speculation overhead

For every split-A measurement we compute the observed macro-step time, `B·E[γ] / throughput`, and subtract the calibrated roofline time. We fit the residual by least squares as `c_base + c0·[γ > 0] + c1·γ`. The fitted `c0 + c1·γ` is therefore **inferred from throughput**: it absorbs whatever the roofline model omits when speculation is on, including drafter compute, proposer work, rejection sampling, and synchronization. We did not time these components separately. The controller with overhead uses `t_macro = t_roof + c_base + c0·[γ > 0] + c1·γ`.

### 3.3 Policies

* **Fixed:** no speculation (γ = 0) and static γ ∈ {1, 2, 3, 4}.
* **Roofline, raw α:** the midterm controller.
* **Roofline, corrected α.**
* **Roofline, positional E** (ablation: acceptance model changed, no overhead).
* **Corrected α + overhead** (ablation: overhead added, geometric acceptance kept).
* **Positional E + overhead.**
* **Feedback (model-free):** for each batch size it keeps a running mean of tokens/s for each γ, explores each γ twice, then runs ε-greedy with ε = 0.1 for 40 rounds. Each observation is resampled from the two measured split-A runs for that (batch, γ) cell. Because its outcome depends on the replay seed, we report it over 100 seeds.
* **Reference policy:** the γ with the highest mean throughput on the fit split, applied to the test split. It is a natural baseline, *not* an upper bound. A model-based policy can beat it when split noise misleads a per-cell argmax, and it does in two of our four cases.

### 3.4 Evaluation protocol

Prompts come from Alpaca [8], split into disjoint sets A and B of 1,000 each. Every (γ, batch) cell is measured twice on each split. Fitted policies see only the fit split; all policies are scored on the other split by **worst-case throughput shortfall** against that split's per-batch best γ, over batch sizes 1 to 64. We run both directions, A→B and B→A.

## 4 Implementation Details and Code Snippets

Table 1. Main components.

| File | Role |
|---|---|
| `cost_model.py`, `controller.py` | Roofline constants and macro-step time; static, adaptive (EWMA, observed-trial estimator) and oracle policies |
| `simulator.py`, `run_experiments.py` | Discrete-event server (Poisson arrivals, continuous batching, max batch 64); experiments E1–E3 |
| `hw/step1`–`step6` | V100 environment, calibration, grid, policy comparison |
| `hw/final_runs.py` | A100 calibration, grids over splits A/B with per-position acceptance, Poisson serving sweep |
| `hw/aggregate_serving.py` | Raw per-request TPOT file → serving summary (percentiles, goodput at 8 SLOs) |
| `analysis_final.py` | Policy fitting and held-out scoring in both directions, overhead ablation, 100-seed feedback replay, figures |
| `vllm_integration.py` | Controller-to-vLLM decision rule; per-step proposer hook points (not landed) |

**Decision rule** (shared by simulator and hardware analysis):

```python
def best_gamma(B, E, t_macro, gammas):
    return max(gammas, key=lambda g: E[g] / t_macro(B, g))
```

**Calibration** differences two plain-decode generation lengths (32 and 288 tokens) at each batch size to cancel prefill and per-call cost, then fits `t_mem` and `t_flop` by least squares.

**Overhead inference** (fit split only):

```python
resid = B * E[g] / thr - (t_mem + t_flop * B * (g + 1))
# least squares: resid ~ c_base + c0*[g > 0] + c1*g
t_macro = lambda B, g: t_mem + c_base + t_flop*B*(g+1) + c0*(g > 0) + c1*g
```

**Serving client.** TPOT is `(t_last − t_first) / (n_tokens − 1)`, where `n_tokens` comes from the server's usage record (`stream_options.include_usage`). With speculation a streamed chunk can carry several tokens, so counting chunks overstates TPOT. A response without a usage record is now marked failed rather than falling back to chunk counts.

**Engine settings.** vLLM 0.11.0 (V1 engine). A100 runs: transformers 4.57.1, pinned because Colab's preinstalled version broke vLLM 0.11.0's tokenizer; V100 runs: transformers 4.57.6 (`hw/setup_psc.sh`). A100: bf16, FlashAttention, CUDA graphs, `max_num_seqs = 64`, greedy decoding, 256 output tokens, one fresh process per γ. V100: fp16, Triton attention, `enforce_eager`.

## 5 Experiments

### 5.1 Setup

The A100 study uses an A100-SXM4-40GB (Colab), Qwen3-8B, n-gram (prompt lookup 2–5) and EAGLE-3 (RedHatAI head), γ ∈ {0, …, 4}, and batch sizes 1, 2, 4, 8, 16, 32 and 64. The V100 study (midterm) uses a V100-32GB, Qwen2.5-7B, n-gram only, six synthetic prompts and single runs, so we use it only qualitatively. Plain-decode calibration on the A100 gives t_mem = 14.0 ms and t_flop = 0.063 ms per token (R² = 0.998); the V100 gives 22.9 ms and 0.145 ms (R² = 0.94). The simulator setup is unchanged from the midterm (1,500 requests, lognormal output lengths with median 220 and σ = 0.5, so mean ≈ 249; acceptance 0.72 ± 0.12; 5 seeds).

### 5.2 Simulation

In the simulator the throughput-optimal static γ falls from 4 at batch 1 to 1 at batch 64. Under Poisson load the adaptive controller, static γ = 1 and the oracle are within noise past the knee (5.9 ± 0.4 req/s at λ = 20), ahead of γ ≥ 2 and no speculation; adaptation avoids over-speculation but does not beat a well-chosen γ = 1.

### 5.3 Where speculation helps (RQ1)

Full throughput tables (mean ± std over 4 runs) are in `results_final/RESULTS_TABLES.md`. Figure 1 shows the speedup over no speculation.

![Figure 1. A100, Qwen3-8B: throughput of each γ relative to no speculation, versus batch size. EAGLE-3's gain shrinks from +62% to +5%, and γ = 4 becomes a 12% loss at batch 64. n-gram helps only at batch 1 to 4 and loses up to 16% at batch 64.](results_final/fig_rel_pair.png)

For EAGLE-3, γ = 2 or 3 is best from batch 1 to 32 and γ = 1 is marginally best at 64. The value of speculating collapses from +62% to +5%. For n-gram, the best γ is 4 at batch 1, about even with no speculation at 4 to 8, and *no speculation* from batch 16 up, where every γ loses 5 to 16%. The V100 shows the same shape for n-gram (+20% at batch 1, −5% at 64). Acceptance is not geometric. The probability that the first k drafts are all accepted is 0.65, 0.41, 0.22, 0.15 for EAGLE-3, and 0.57, 0.41, 0.33, 0.28 for n-gram, whose conditional acceptance *rises* with position. At batch 1, throughput varies by up to ±10% across prompt samples; at batch ≥ 8 the spread is 1 to 3%.

### 5.4 Held-out policy comparison (RQ2)

Table 2. Held-out worst-case throughput shortfall (%) versus the test split's per-batch best γ. Lower is better. Feedback is shown at seed 0 and as median (range) over 100 replay seeds.

| Policy | EAGLE-3 A→B | EAGLE-3 B→A | n-gram A→B | n-gram B→A |
|---|---|---|---|---|
| no-spec | 38.5 | 40.1 | 10.1 | 17.6 |
| best static γ ≥ 1 | 1.5 (γ=2) | 2.6 (γ=2) | 15.7 (γ=2) | 16.3 (γ=3) |
| roofline, raw α (midterm) | 8.6 | 10.0 | 16.6 | 17.2 |
| roofline, corrected α | 8.6 | 10.0 | 15.7 | 16.6 |
| roofline, positional E | 8.6 | 10.0 | 15.8 | 16.6 |
| corrected α + overhead | 1.7 | 2.9 | **1.5** | **3.7** |
| positional E + overhead | **1.5** | 2.6 | 2.8 | 3.9 |
| feedback, seed 0 | 8.6 | 2.6 | 2.0 | 9.8 |
| feedback, 100 seeds | 1.4 (0.3–8.6) | 2.5 (0.0–10.0) | 10.1 (1.1–10.1) | 9.8 (9.8–9.8) |
| reference (fit-split argmax) | 1.4 | 2.5 | 2.0 | 9.8 |

**n-gram needs adaptation, and only the overhead-aware controllers deliver it reliably.** Every fixed policy is at least 10.1% short somewhere: speculation helps at batch 1 to 2 and hurts from 16 up, so no single setting is right. The two overhead-aware controllers are 1.5 to 3.9% short in both directions. The reference policy is 2.0% short A→B but 9.8% B→A, so the corrected-α + overhead controller beats it in both directions (1.5% and 3.7%).

**For EAGLE-3 a well-chosen static γ is enough.** Static γ = 2 is 1.5 to 2.6% short, and the overhead-aware controllers find γ = 2 or 3 from the fit split alone. The neighbors γ = 1 and γ = 4 are 14 to 17% short somewhere.

**The feedback learner is not reliable at this sample size.** Its seed-0 n-gram result (2.0%) is a favorable draw: over 100 replay seeds on the same split the median is 10.1% and the range 1.1 to 10.1%, and B→A every seed lands at 9.8%. With two measured runs per cell and ±10% noise at batch 1, a model-free learner cannot separate close arms; a cost model shares strength across batch sizes and does not have this problem.


### 5.5 Serving goodput under a TPOT SLO (RQ4)

We served EAGLE-3 with γ ∈ {0, 1, 2, 3}, one server per γ, replaying 150 split-B prompts at Poisson rates of 2 to 16 req/s. Goodput is completed requests per second whose TPOT meets the SLO. Table 3 reports the four fixed settings.

Table 3. EAGLE-3 serving on the A100. TPOT p50/p99 (ms) and goodput (req/s, γ = 0/1/2/3) at 12 and 16 ms SLOs. Best goodput in bold.

| Rate | γ=0 | γ=1 | γ=2 | γ=3 | goodput @12 ms | goodput @16 ms |
|---|---|---|---|---|---|---|
| 2 | 14.6/14.8 | 10.1/11.3 | 8.9/10.5 | 8.9/11.5 | 0 / 1.75 / 1.75 / **1.76** | 1.72 / 1.75 / 1.75 / **1.76** |
| 8 | 16.1/16.4 | 11.6/13.3 | 10.1/12.9 | 10.0/13.1 | 0 / 3.93 / **5.96** / 5.60 | 2.38 / 6.34 / 6.43 / **6.46** |
| 12 | 17.2/17.3 | 12.9/14.8 | 11.3/14.4 | 11.3/14.9 | 0 / 2.00 / **6.01** / 5.38 | 0.56 / 8.83 / 9.01 / **9.07** |
| 16 | 18.1/18.6 | 14.1/16.0 | 14.1/17.2 | 13.4/17.2 | 0 / 1.09 / 2.90 / **3.49** | 0.07 / **10.77** / 9.96 / 9.87 |

![Figure 2. EAGLE-3 serving on the A100. Left: TPOT p50 (line) and p99 (band). Middle and right: goodput at 12 ms and 16 ms SLOs; the dotted line is the offered load.](results_final/fig_serving.png)

No speculation had zero measured goodput at every tested SLO of 14 ms or tighter, at all five rates. With speculation, the goodput-maximizing γ depends on load and SLO. At a 12 ms SLO the best γ is 2 at 8 to 12 req/s and 3 at 16 req/s; γ = 1 delivers about two thirds of the best at 8 req/s (3.93 vs 5.96) and about one third at 12 and 16 req/s. At a 16 ms SLO and 16 req/s, γ = 1 is best (10.8 vs 9.9 req/s) because longer speculation widens the TPOT tail (p99 17.2 vs 16.0 ms). Across 8 SLOs (10 to 18 ms) and 5 rates, γ = 2 is within 3% of the best in 31 of 40 cells; every miss is at 16 req/s or a 10 ms SLO. A goodput-optimal controller would need tail TPOT in its objective, not only mean throughput.

**Provenance.** The summary behind Table 3 (`results_final/serve_eagle_summary.csv`) was computed on the Colab VM from per-request token-counted TPOTs, with the same formulas as `hw/aggregate_serving.py`. The raw per-request file and server logs were lost when the VM was recycled, and a rerun was not possible because no A100 was available. The run used the earlier client, which could fall back to chunk counts when a usage record was missing. Total output tokens are identical (38,321) for γ = 0 to 3 at 2 req/s, which would not hold if speculative runs had counted chunks.

## 6 Analysis, Ablations, and Findings

### 6.1 The missing term is speculation overhead, not the acceptance model

![Figure 3. One change at a time, in both split directions. Changing the acceptance model (grey bars) does nothing; adding the overhead term inferred from the fit split (blue bars) brings the controller to 1.5–3.9% worst-case shortfall. Dotted line: best fixed γ, including no speculation.](results_final/fig_ablation.png)

Table 2 and Figure 3 change one component of the controller at a time. Swapping the geometric acceptance model for the measured positional one, with no overhead term, leaves the worst case at 8.6 to 10.0% (EAGLE-3) and 15.8 to 16.6% (n-gram). Keeping the bias-corrected geometric model and adding the inferred overhead drops it to 1.7 to 2.9% (EAGLE-3) and 1.5 to 3.7% (n-gram), in both split directions. Once the overhead term is present, the choice of acceptance model barely matters.

The inferred terms are stable across splits: `c0 + c1·γ` = 1.6 + 2.4γ ms (A) and 1.9 + 2.2γ ms (B) for EAGLE-3, and 6.3 + 3.9γ ms (A) and 6.9 + 3.0γ ms (B) for n-gram. Against a 14 ms decode step, the n-gram fixed term alone is 45%, which is why n-gram cannot pay off at large batch even though its acceptance (≈0.6 for the first token) is respectable. We attribute this cost to speculation as a whole. Plausible contributors are EAGLE-3's drafter forward passes and, for n-gram, CPU-side proposal and host-device synchronization, but we did not time them separately. The midterm V100 study had already noted that the roofline controller "never predicts speculation should be turned off"; the inferred overhead explains why.

### 6.2 How robust is the overhead result?

**Bootstrap.** We resampled the runs inside every (split, γ, batch) cell 2,000 times, refit every policy and rescored it (`analysis_robustness.py`). Adding the overhead term lowers the worst-case shortfall of the same model in 100% of paired resamples for n-gram A→B, 91% for n-gram B→A, 93% for EAGLE-3 B→A and 78% for EAGLE-3 A→B. The *point* values are less certain than Table 2 suggests: with two runs per cell and ±10% noise at batch 1, the 95% intervals of the overhead-aware controllers reach 12 to 26% at the top, while the roofline controller's n-gram failure is tight (15.1–16.4% A→B). The comparison is robust; the exact 1.5% is not.

**Extrapolation in batch size.** Fit on batch ≤ 16 (split A) and scored at batch 32 and 64 (split B), the overhead-aware controllers pick the best γ for n-gram (0.0% shortfall) where the roofline controller loses 15.7%. For EAGLE-3 every controller is within 1.5% at large batch, so this test does not separate them.

**A second GPU.** On the midterm V100 grid (n-gram, one run per cell, synthetic prompts), leave-one-batch-out validation shows that the constant overhead term does *not* help: 15.5% worst case, against 14.0% for the best fixed γ. The inferred overhead there grows with batch size (for γ = 1, from about 11 ms at batch 1 to 43 ms at batch 64), so a constant term under-prices speculation at batch 32. Adding a batch-scaled term `c2·B·[γ > 0]` reduces the V100 worst case to 5.9% and leaves the A100 results unchanged or slightly better (n-gram B→A: 3.9% to 3.7%). We added this term after seeing the failure, so we treat it as exploratory; `analysis_robustness.py` fits and scores it alongside the constant term.

**Acceptance estimation.** vLLM's raw acceptance fraction (0.50 for both drafters) is well below the α that reproduces the measured acceptance lengths (0.65 EAGLE-3, 0.64 n-gram). Correcting it alone does not help, because a higher α pushes an over-optimistic model toward longer speculation.

### 6.3 What did not work, and corrections to our earlier results

**Pre-midterm A100 numbers.** Our earlier draft (`reports/final_report.md` at commit `da54d5b`) reported EAGLE-3 gains of +110% at batch 1 and +68% at batch 64, n-gram helping at every load, and 0.0% shortfall for the feedback learner. The rerun gives +62% and +5%, n-gram −16% at batch 64, and a seed-sensitive learner. The causes were `enforce_eager` (which nearly doubled the per-step floor, 26.8 vs 14.0 ms, so speculation was amortizing launch overhead), six repetitive synthetic prompts that inflated prompt-lookup acceptance, and scoring the learner on its own training grid.

**Chunk counting.** Our first serving run counted stream chunks as tokens, which made γ = 1 look slower than no speculation (17.1 vs 14.6 ms TPOT at 2 req/s); counting tokens gives 10.1 ms.

**Simulation versus hardware.** The simulator got the shape right but assumed a free n-gram drafter, which made γ = 1 look universally safe.

### 6.4 End-to-end adaptive serving (simulation)

vLLM 0.11.0 fixes `num_speculative_tokens` at engine construction, so we could not run a per-step adaptive server on the GPU (Section 5.5 reports fixed-γ servers). We therefore test the adaptive controller end to end in the discrete-event simulator (`sim_adaptive_serving.py`), with the measured A100 n-gram overhead (c0 = 6.3 ms, c1 = 3.9 ms/token) added to the simulator's *true* per-step timing. Two online controllers run the identical `AdaptiveController` code and differ only in the latency model they believe when choosing γ: one uses the overhead-aware cost model, the other a roofline model without the per-step overhead — the configuration our ablation targets, and a stand-in for the SmartSpec-style goodput objective (online acceptance estimate + a batch-latency model) [6]. It is not the authors' code. Across arrival rates (12 seeds, end-to-end-latency SLO 30 ms/token), the overhead-aware controller selects γ ≈ 2.0 at every load — matching the per-step oracle (γ ≈ 2.0) — and stays within 0.0% of the oracle's end-to-end goodput. The roofline-belief controller over-speculates to γ ≈ 3.0 and is up to 11.4% short at the saturation knee (λ ≈ 20 req/s); no single static γ is robust either (γ = 1 is 16% short, γ = 3 is 12%), though γ = 2 happens to be near-optimal here and the adaptive controller finds it online (Figure 4). This carries the offline finding into a serving loop: a goodput controller that omits the per-step overhead over-speculates, and the overhead-aware one does not. It is a simulation calibrated to our A100 measurements, not a hardware run and not a comparison against the authors' systems.

![Figure 4. End-to-end adaptive serving in the calibrated simulator (12 seeds, 1,000 requests/run). Throughput (left) and goodput at a 30 ms/token end-to-end SLO (right) versus arrival rate. The overhead-aware adaptive controller (blue) tracks the per-step oracle (black); the roofline-belief controller (red) — a SmartSpec-style objective without the per-step overhead — over-speculates (mean γ ≈ 3.0 vs 2.0) and loses up to 11.4% goodput at the knee. The server saturates near λ ≈ 13–20 req/s, so goodput falls for all policies past the knee.](results_final/fig_sim_adaptive.png)

## 7 Conclusion, Discussion, and Limitations

The best speculation length depends on load, and how much depends on the drafter. For n-gram on the A100 the answer flips from "speculate four tokens" to "do not speculate", and every fixed setting loses at least 10% somewhere. For EAGLE-3, γ = 2 works across loads, but its neighbors lose 14 to 17%. In both cases a cost-model controller fit on one prompt split stays within 1.5 to 3.9% of the per-load optimum on the other split, in both directions, *provided it includes the per-step cost of speculation*. That term, inferred from throughput, is what our midterm controller was missing; the acceptance model and its bias correction were not the problem. Under a TPOT SLO, speculation is required for tight SLOs and the best γ depends on the SLO as well as the load, so a goodput controller should include tail latency in its objective.

**Limitations.** (1) On hardware γ is chosen per load level from offline measurements, not changed per step inside a running engine; vLLM 0.11.0 fixes `num_speculative_tokens` at engine construction, so we provide the per-step proposer patch as reference code (`vllm_integration.py`, Tier 2) but could not validate it on the GPU. (2) The hardware serving study reports fixed-γ servers only; the adaptive server is evaluated in simulation (Section 6.4), not on the GPU. (3) The comparison against a SmartSpec-style objective is in simulation (Section 6.4); we did not run the authors' systems or TurboSpec on hardware. (4) The overhead is inferred from throughput, not measured per component, and on the V100 its constant form fails (Section 6.2). (5) The raw serving file was not retained (Section 5.5). (6) One model per GPU, greedy decoding, 256-token outputs, Alpaca prompts.

**Future work.** Validating the per-step γ proposer patch on the GPU with the overhead-aware cost model as the decision rule; tail-aware goodput objectives; component-level timing of the overhead; a hardware head-to-head against SmartSpec and TurboSpec.

## 8 Team Member Contributions

| Member | Contributions |
|---|---|
| Vaishnavi Athrey Ramesh | Roofline cost model (`cost_model.py`); `AdaptiveController` and observed-trial estimator (`controller.py`); vLLM integration design (`vllm_integration.py`); V100 setup, calibration, grid and policy comparison (`hw/setup_psc.sh`, `hw/step1`–`step6`); initial A100/EAGLE-3 notebook (`psd_hw.py`, `colab_feedback_cell.py`). |
| Aritra Raychaudhuri | Discrete-event simulator and e2e goodput metric (`simulator.py`); batch-only ablation and E1–E3 (`run_experiments.py`); A100 runs with disjoint prompt splits, per-position acceptance and the serving sweep (`hw/final_runs.py`, `hw/aggregate_serving.py`); held-out evaluation, overhead ablation and feedback replay (`analysis_final.py`); final report and poster. |

## References

[1] Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. ICML, 2023.

[2] C. Chen, S. Borgeaud, G. Irving, et al. Accelerating large language model decoding with speculative sampling. arXiv:2302.01318, 2023.

[3] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. ICML, 2024.

[4] W. Kwon, Z. Li, S. Zhuang, et al. Efficient memory management for large language model serving with PagedAttention. SOSP, 2023.

[5] S. Williams, A. Waterman, and D. Patterson. Roofline: An insightful visual performance model for multicore architectures. CACM 52(4), 2009.

[6] X. Liu, J. Park, L. Hu, W. Kwon, Z. Li, C. Zhang, K. Du, X. Mo, K. You, A. Cheung, Z. Deng, I. Stoica, and H. Zhang. TurboSpec: Closed-loop speculation control system for optimizing LLM serving goodput. arXiv:2406.14066v3, 2025. Version 1 (2024), "Optimizing speculative decoding for serving large language models using goodput", introduced SmartSpec.

[7] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. arXiv:2503.01840, 2025.

[8] R. Taori, I. Gulrajani, T. Zhang, et al. Stanford Alpaca: An instruction-following LLaMA model. GitHub, 2023.
