<!--TITLE:Goodput-Aware Adaptive Speculative Decoding for Batched LLM Serving: Final Report-->
<!--AUTHOR:Vaishnavi Athrey Ramesh|Carnegie Mellon University|vathreyr@andrew.cmu.edu ## Aritra Raychaudhuri|Carnegie Mellon University|araychau@andrew.cmu.edu-->

## Abstract

Speculative decoding lets a cheap drafter propose gamma tokens that the target verifies in one pass. vLLM fixes gamma at startup, although the best value should depend on load. We build a roofline cost model and controller for gamma, a discrete-event simulator, and a hardware study of n-gram and EAGLE-3 drafting in vLLM 0.11.0 on an A100 (Qwen3-8B) and a V100 (Qwen2.5-7B). On the A100, with CUDA graphs and realistic prompts, speculation's value collapses with load: EAGLE-3 gains 62% at batch 1 and 5% at batch 64, and n-gram goes from +14% to −16%. Fitting policies on one prompt split and scoring them on a disjoint one, every static n-gram setting (including no speculation) is 10 to 17% short of the per-load optimum somewhere, while adaptive policies are 2 to 3% short. For EAGLE-3 a well-chosen static gamma is near optimal, and the cost-model controller finds it without tuning. An ablation shows the pure roofline controller fails because it omits the per-step cost of speculation, not because of its acceptance model; a two-parameter fitted overhead term fixes it. Under a TPOT SLO, speculation is required below 14.6 ms and the goodput-optimal gamma shifts with both load and SLO. We also show that our earlier A100 results were inflated by eager-mode execution, synthetic prompts, and a learner scored on its own training data.

## 1 Introduction

A language model decodes one token per forward pass of the target model, and on current GPUs that pass is dominated by reading weights and the KV cache from memory. Speculative decoding [1, 2] lets a cheap drafter propose gamma tokens that the target verifies in one pass, so an accurate drafter yields several tokens per pass. The speculation length gamma trades expected accepted tokens against verification cost. At small batch the decode is memory bound and verifying extra positions is nearly free. At large batch the verify pass approaches the compute bound regime, and rejected positions waste work. vLLM [4] nevertheless fixes gamma once, when the engine is built.

We treat gamma as a scheduling decision and ask four research questions. **RQ1:** Does the throughput-optimal gamma actually move with load on real hardware, and how much does that depend on the drafter and the GPU? **RQ2:** Can a controller that only sees signals a serving engine already has (batch size, acceptance statistics, a calibrated cost model) pick gamma well, when it is evaluated on data it was not fit to? **RQ3:** When the cost model is wrong, which part of it is wrong? **RQ4:** Does adaptivity change request-level goodput under a per-token latency SLO?

Our contributions:

1. A roofline cost model for a propose-verify macro step, calibrated by plain-decode microbenchmarks on a V100 and an A100, and a discrete-event serving simulator that reuses the same controller object as the hardware path.
2. A measured study of n-gram and EAGLE-3 speculative decoding in vLLM 0.11.0 across batch size 1 to 64 on two GPUs, with realistic prompts, repeated runs, and per-position acceptance.
3. A held-out evaluation protocol (fit on one prompt split, score on a disjoint one) that replaces an earlier evaluation of ours that scored a learner on the same data it learned from. Under this protocol we compare static gamma, three cost-model controllers, and a model-free feedback controller.
4. An ablation showing that the pure roofline model fails because it omits the fixed per-step cost of speculation (drafter forward pass or CPU proposer, plus rejection sampling), not because of the acceptance model. A two-parameter overhead term fit on the training split brings the cost-model controller within noise of the best achievable policy on both drafters.
5. A Poisson serving sweep with per-request TPOT on the A100, reporting goodput at several SLOs and p50/p90/p99 TPOT.

## 2 Related Work

Leviathan et al. [1] and Chen et al. [2] introduced speculative decoding with rejection sampling that preserves the target distribution, and derived the expected tokens per step under an i.i.d. acceptance probability alpha, which we use as the baseline acceptance model. EAGLE [3] and EAGLE-3 [7] train a lightweight drafter on target features and reach much higher acceptance than model-free drafters; we use a public EAGLE-3 head for Qwen3-8B. Prompt-lookup (n-gram) drafting needs no model and is our low-acceptance case. vLLM [4] provides continuous batching and speculative decoding but exposes gamma as a static flag. The roofline model [5] motivates our memory-bound versus compute-bound cost model.

The closest work is **SmartSpec** [6], which chooses the speculation length per step to maximize goodput, using a moving average of acceptance and a batch-latency model fit to profiles. Our project is a reproduction and extension of that premise, not a new idea. What we add: (i) a calibrated roofline cost model and an explicit test of where it fails; (ii) an ablation separating acceptance modeling from speculation overhead, and a model-free feedback controller, under a held-out protocol; (iii) two drafters and two GPU generations, including a correction of our own earlier A100 numbers, which eager-mode execution and synthetic prompts had inflated. We did not re-implement SmartSpec, so we make no head-to-head performance claim against it (Section 7).

## 3 Methodology

### 3.1 Roofline cost model

A target pass over n token positions costs `t_target(n) = t_mem + t_flop * n`. For batch B and speculation length g, one macro step costs

`t_macro(B, g) = g * t_draft(B) + t_target(B * (g + 1))`.

Under i.i.d. acceptance with probability alpha, the expected tokens emitted per request per step is `E[g] = (1 - alpha^(g+1)) / (1 - alpha)`. The controller selects

`g* = argmax_g  E[g] / t_macro(B, g)`.

Because `t_macro` grows with `B * (g + 1) * t_flop`, the model predicts that g* falls with batch size and rises with alpha.

### 3.2 Acceptance estimation

vLLM reports accepted draft tokens divided by drafted tokens. Acceptance stops at the first rejection, so this fraction is biased low relative to alpha: at alpha = 0.72 and g = 4 its expectation is about 0.47, which pushes a controller toward short speculation. In simulation we use an *observed-trial* estimator whose denominator counts only resolved positions (accepted tokens plus the one terminating rejection). On hardware we recover alpha by inverting the mean acceptance length `L` reported by vLLM, solving `E[g; alpha] = L` for alpha. This removes the normalization bias but still assumes geometric acceptance.

### 3.3 Policies

* **Static gamma** and **no speculation** (g = 0): the status quo.
* **cm-geometric:** cost model plus geometric acceptance, with alpha taken from vLLM's raw accepted fraction. This is the controller the midterm deployed on hardware.
* **cm-corrected:** same, with alpha from the length inversion in 3.2.
* **cm-positional:** replaces `E[g]` with the measured mean acceptance length at each g (equivalently, the cumulative per-position acceptance curve), and adds a two-parameter speculation overhead, `c0 * [g > 0] + c1 * g`, to `t_macro`. Both are fit on the training split only.
* **feedback:** model-free. For each load bucket it keeps a sample mean of observed tokens/s for each candidate g (including 0), explores each g twice, then runs epsilon-greedy with epsilon = 0.1. It needs only the tokens/s and batch size an engine already logs.
* **Oracle (reference):** best g per load on the *test* split. Not realizable.

In the simulator the adaptive controller additionally runs online at every step with an EWMA acceptance estimate (decay 0.9). A batch-only ablation freezes alpha to isolate the value of the online estimate.

### 3.4 Evaluation protocol

On hardware we draw prompts from Alpaca [8] and split them into two disjoint sets, A and B. Every (gamma, batch) cell is measured twice on each split. All fitted policies (cm-*, feedback) see only split-A measurements. Every policy is then scored on split B by its **worst-case throughput shortfall** relative to the split-B oracle across the batch sweep. This measures whether a policy is bad at *any* load, which is what a static setting risks. We also report the mean shortfall and the run-to-run noise floor. The earlier version of this study (our pre-midterm notebook) replayed the feedback learner over the same grid it was scored on, which makes a 0% shortfall true by construction. We report it here only as a cautionary note (Section 6.3).

## 4 Implementation Details and Code Snippets

The code is in one repository; the key files are listed in Table 1.

Table 1. Main components.

| File | Role |
|---|---|
| `cost_model.py` | `HardwareModel` roofline constants, `macro_step_seconds`, `expected_tokens_per_step`, `load_calibrated()` |
| `controller.py` | `StaticPolicy`, `NoSpecPolicy`, `AdaptiveController` (EWMA, observed-trial estimator), `OraclePolicy`, batch-only ablation |
| `simulator.py`, `run_experiments.py` | Discrete-event server (Poisson arrivals, continuous batching, max batch 64, heterogeneous/drifting acceptance); experiments E1–E3 |
| `hw/step3_calibrate.py`, `hw/step4_grid.py`, `hw/step5_policies.py` | V100 calibration, gamma x batch grid, policy comparison |
| `hw/final_runs.py` | A100 runs: calibration, grid over Alpaca splits A/B with per-position acceptance, Poisson serving sweep |
| `analysis_final.py` | Held-out policy fitting/scoring, goodput at multiple SLOs, all A100 figures |
| `vllm_integration.py` | Controller-to-vLLM decision rule (Tier 1) and the proposer hook points for per-step control (Tier 2, not landed) |

**Controller objective.** The same decision rule is used by the simulator and the hardware path:

```python
def _best_gamma(self, batch_size, alpha):
    best_g, best = 1, -1.0
    for g in range(1, self.gamma_max + 1):
        score = expected_tokens_per_step(alpha, g) / \
                self.hw.macro_step_seconds(batch_size, g)
        if score > best:
            best, best_g = score, g
    return best_g
```

**Calibration** cancels prefill and per-call overhead by differencing two generation lengths at the same batch, then fits `t_mem`, `t_flop` against B:

```python
for B in BATCHES:
    t1 = best_of_3(generate(B, max_tokens=32,  ignore_eos=True))
    t2 = best_of_3(generate(B, max_tokens=288, ignore_eos=True))
    step = (t2 - t1) / (288 - 32)          # seconds per decode step
k, b = np.polyfit(batches, steps, 1)       # t_flop = k, t_mem = b
```

**Grid measurement** reads vLLM's spec-decode counters (`num_drafts`, `num_draft_tokens`, `num_accepted_tokens`, and the per-position accepted-token vector) before and after each `generate` call and differences them.

**Positional cost model with fitted overhead** (split A only):

```python
step = B * E_pos[g] / thr                    # measured seconds per macro step
resid = step - (t_mem + t_flop * B * (g + 1))
# least squares: resid ~ c_base + c0*[g>0] + c1*g
g_star = argmax_g E_pos[g] / (t_mem + c_base + t_flop*B*(g+1) + c0*[g>0] + c1*g)
```

**Serving sweep.** For each gamma we launch `vllm serve` with `--speculative-config`, replay 150 Alpaca prompts with Poisson arrivals at 2 to 16 req/s, stream completions, and record per-request TPOT `(t_last - t_first) / (n_tokens - 1)`, where `n_tokens` comes from the server's usage record rather than the number of streamed chunks. Goodput is computed afterwards for any SLO.

**Engine settings.** vLLM 0.11.0, V1 engine. V100: fp16, Triton attention, `enforce_eager`. A100: bf16, FlashAttention, CUDA graphs on, `max_num_seqs = 64`, greedy decoding, 256 output tokens. Each gamma runs in a fresh process.

## 5 Experiments

### 5.1 Setup

Table 2. Hardware configurations.

| | V100 study | A100 study |
|---|---|---|
| GPU | V100-SXM2-32GB (PSC) | A100-SXM4-40GB (Colab) |
| Target | Qwen2.5-7B-Instruct | Qwen3-8B |
| Drafters | n-gram (lookup 2–5) | n-gram; EAGLE-3 (RedHatAI head) |
| gamma | 0, 1, 2, 4, 6 | 0, 1, 2, 3, 4 |
| Batch | 1–64 | 1, 2, 4, 8, 16, 32, 64 |
| Prompts | 6 synthetic, repetitive | Alpaca, disjoint splits A/B |
| Repeats | 1 | 2 per split (4 per cell) |

The simulator configuration is unchanged from the midterm: 1,500 requests per run, lognormal output lengths (mean 220), per-request acceptance mean 0.72 (spread 0.12), max batch 64, an e2e SLO of 45 ms per output token including queue wait, and 5 seeds.

### 5.2 Simulation (E1–E3)

In the cost model the throughput-optimal static gamma falls from 4 at batch 1–4 to 3 at 8–16, 2 at 32–48, and 1 at 64 and above. Under the Poisson goodput sweep every policy is equal below saturation. From the knee (λ = 20 req/s) on, the adaptive controller, static gamma 1, and the oracle are within noise of each other and above every gamma ≥ 2: at λ = 20 they reach 5.9 ± 0.4 req/s against 5.3 for gamma 2, 2.8 for gamma 4, and 3.0 for no speculation. Under within-request acceptance drift, online estimation lowers the mean gamma from 1.21 (batch-only) to 1.02 but does not measurably raise goodput (2.06 ± 0.11 vs 2.03 ± 0.11). In simulation, adaptation avoids the losses of over-speculation but does not beat a well-chosen gamma 1.

### 5.3 Calibration

Table 3. Fitted roofline constants (plain decode).

| GPU, model | t_mem | t_flop | R² |
|---|---|---|---|
| V100, Qwen2.5-7B (eager) | 22.9 ms | 0.145 ms/token | 0.94 |
| A100, Qwen3-8B (CUDA graphs) | 14.0 ms | 0.063 ms/token | 0.998 |

On the A100 the plain-decode step grows from 14.1 ms at batch 1 to 18.0 ms at batch 64, a clean linear fit. Decode is memory bound, but not so memory bound that verification is free: at batch 64 and gamma = 4 the verify pass covers 320 positions, which the model prices at about 20 ms of compute on top of the 14 ms floor. Our pre-midterm A100 calibration, run with `enforce_eager`, had reported t_mem = 26.8 ms with R² of 0.3 to 0.5. Comparing the two, roughly half of each eager-mode step was Python and kernel-launch overhead. That overhead hid the compute slope and, as Section 6.3 shows, inflated the apparent benefit of speculation.

### 5.4 Where speculation helps (RQ1)

Tables 4 and 5 give the A100 grids (mean ± std over 4 runs: 2 prompt splits × 2 repeats). Figure 1 plots the speedup over no speculation.

Table 4. EAGLE-3, A100, Qwen3-8B: throughput (tok/s). Best per row in bold.

| Batch | no-spec | γ=1 | γ=2 | γ=3 | γ=4 | best vs no-spec |
|---|---|---|---|---|---|---|
| 1 | 70 ± 0 | 99 ± 3 | 112 ± 8 | **113** ± 10 | 107 ± 12 | +62% |
| 4 | 277 ± 1 | 384 ± 11 | **436** ± 21 | 430 ± 30 | 404 ± 47 | +57% |
| 16 | 1053 ± 2 | 1299 ± 24 | **1416** ± 14 | 1414 ± 23 | 1304 ± 21 | +35% |
| 32 | 1970 ± 7 | 2308 ± 19 | **2411** ± 31 | 2401 ± 42 | 2060 ± 13 | +22% |
| 64 | 3551 ± 24 | **3743** ± 79 | 3665 ± 112 | 3686 ± 123 | 3120 ± 85 | +5% |

Table 5. n-gram (prompt lookup), A100, Qwen3-8B: throughput (tok/s). The last column compares the best speculative setting to no-spec.

| Batch | no-spec | γ=1 | γ=2 | γ=3 | γ=4 | best γ≥1 vs no-spec |
|---|---|---|---|---|---|---|
| 1 | 70 ± 0 | 73 ± 7 | 78 ± 8 | 78 ± 9 | **79** ± 10 | +14% |
| 4 | 277 ± 1 | 283 ± 11 | 285 ± 10 | 283 ± 12 | **289** ± 19 | +4% |
| 8 | **547** ± 2 | 531 ± 6 | 542 ± 4 | 528 ± 5 | 538 ± 7 | −1% |
| 16 | **1053** ± 2 | 992 ± 6 | 997 ± 12 | 989 ± 16 | 989 ± 11 | −5% |
| 64 | **3551** ± 24 | 2949 ± 21 | 2977 ± 25 | 2982 ± 19 | 2924 ± 24 | −16% |

![Figure 1. Speedup over no speculation versus batch size on the A100. Left: EAGLE-3, whose gain shrinks from +62% to +5% and whose γ=4 setting becomes a loss at batch 64. Right: n-gram, which helps only at batch 1 to 4 and costs up to 16% at batch 64.](results_final/fig_rel_pair.png)

**The optimum moves with load for both drafters, by different amounts.** For EAGLE-3, γ = 2 or 3 is best from batch 1 to 32, and γ = 1 is marginally best at 64. The *value* of speculating collapses from +62% to +5%, and an over-long setting (γ = 4) turns into a 12% loss at batch 64. For n-gram, the optimum flips from γ = 4 at batch 1 to 2 to *no speculation* from batch 4 to 8 upward, and every speculative setting loses 5 to 16% at batch 16 and above. The same qualitative shape holds on the V100 (n-gram +20% at batch 1, −5% at batch 64; Section 6.4).

**Acceptance is not geometric.** The measured probability that the first k drafted tokens are all accepted (from the γ = 4 runs, split A) is 0.65, 0.41, 0.22, 0.15 for EAGLE-3 and 0.57, 0.41, 0.33, 0.28 for n-gram. The conditional acceptance for n-gram *rises* with position (0.72, 0.80, 0.85) because a prompt-lookup match that starts tends to continue. At small batch, throughput varies by up to ±10% across prompt samples because per-prompt acceptance varies. At batch 8 and above the run-to-run spread is 1 to 3%.

### 5.5 Held-out policy comparison (RQ2, RQ3)

Table 6 scores every policy on split B after fitting on split A. "Worst" is the largest shortfall versus the split-B oracle over the 7 batch sizes; "mean" averages over them. The split-A oracle (pick the best gamma on A, apply it to B) is the ceiling for any policy fit on A. It is not 0% because of measurement noise between splits.

Table 6. Held-out throughput shortfall versus the per-load oracle (%), A100. Lower is better.

| Policy | EAGLE-3 worst | EAGLE-3 mean | n-gram worst | n-gram mean |
|---|---|---|---|---|
| no-spec | 38.5 | 26.8 | 10.1 | 2.2 |
| static γ=1 | 14.3 | 8.5 | 16.6 | 6.2 |
| static γ=2 | **1.5** | 0.3 | 15.7 | 4.6 |
| static γ=3 | 1.7 | 0.8 | 15.8 | 5.2 |
| static γ=4 | 16.4 | 8.6 | 17.3 | 5.2 |
| cm-geometric (midterm controller) | 8.6 | 3.2 | 16.6 | 4.9 |
| cm-corrected | 8.6 | 4.6 | 15.7 | 4.9 |
| ablation: positional acceptance, no overhead | 8.6 | 3.5 | 15.8 | 5.0 |
| ablation: corrected geometric + overhead | 1.7 | 0.9 | **1.5** | 0.6 |
| cm-positional | **1.5** | 0.3 | 2.8 | 1.1 |
| feedback | 8.6 | 1.6 | 2.0 | 0.5 |
| split-A oracle (ceiling) | 1.4 | 0.3 | 2.0 | 0.3 |

![Figure 2. Held-out worst-case shortfall per policy (fit on split A, scored on split B). For n-gram, only the adaptive policies (cm-positional, feedback) avoid a 10 to 17% loss at some load.](results_final/fig_shortfall.png)

**n-gram: adaptation is necessary.** Every fixed policy, including turning speculation off, is 10 to 17% short at some load: speculation helps at batch 1 to 2 and hurts above 8. The feedback learner (2.0%) and cm-positional (2.8%) are the only policies near the 2.0% ceiling. Both learn to speculate at small batch and switch speculation off at batch ≥ 16 (feedback from batch 8).

**EAGLE-3: a well-chosen static gamma is enough, but you have to know it.** Static γ = 2 is within noise of the ceiling (1.5%). cm-positional reaches the same 1.5% without being told: fit on split A, it selects γ = 2 at every batch. The neighbors γ = 1 and γ = 4 are 14 to 16% short somewhere.

**The roofline controllers over-speculate.** cm-geometric and cm-corrected pick γ = 4 at small batch and lose 8.6% (EAGLE-3) and 16 to 17% (n-gram). For n-gram they never turn speculation off. The midterm's bias correction alone (cm-corrected) does not help, because it fixes an input of a model whose structure is wrong (Section 6.1).

**The feedback learner is noisy where acceptance is noisy.** On EAGLE-3 it picks γ = 4 at batch 1 from 4 noisy samples per arm (±10% spread there), an 8.6% worst case. Its mean shortfall stays low (1.6%), and during learning it delivers 97% of the split-A oracle's throughput. With more samples per load bucket, as a live server would accumulate, this would shrink. We did not test that.

### 5.6 Serving goodput under a TPOT SLO (RQ4)

We served EAGLE-3 with γ ∈ {0, 1, 2, 3} (one server per γ) and replayed 150 split-B Alpaca prompts at Poisson rates of 2 to 16 req/s. At 16 req/s the running batch approaches the 64-sequence cap (Little's law with the measured latencies gives about 64 to 73 concurrent requests). TPOT counts *tokens*, from the server's usage field: with speculation one streamed chunk can carry several tokens, and our first serving run, which counted chunks, overstated speculative TPOT by about 70%. That run is discarded. Goodput is requests per second whose TPOT meets the SLO.

Table 7. EAGLE-3 serving on the A100: TPOT p50 / p99 (ms) and goodput (req/s) at a 12 ms and a 16 ms TPOT SLO. Best goodput per row in bold.

| Rate | no-spec p50/p99 | γ=1 p50/p99 | γ=2 p50/p99 | γ=3 p50/p99 | goodput@12 ms (γ=0/1/2/3) | goodput@16 ms (γ=0/1/2/3) |
|---|---|---|---|---|---|---|
| 2 | 14.6 / 14.8 | 10.1 / 11.3 | 8.9 / 10.5 | 8.9 / 11.5 | 0 / 1.75 / 1.75 / **1.76** | 1.72 / 1.75 / 1.75 / **1.76** |
| 8 | 16.1 / 16.4 | 11.6 / 13.3 | 10.1 / 12.9 | 10.0 / 13.1 | 0 / 3.93 / **5.96** / 5.60 | 2.38 / 6.34 / 6.43 / **6.46** |
| 12 | 17.2 / 17.3 | 12.9 / 14.8 | 11.3 / 14.4 | 11.3 / 14.9 | 0 / 2.00 / **6.01** / 5.38 | 0.56 / 8.83 / 9.01 / **9.07** |
| 16 | 18.1 / 18.6 | 14.1 / 16.0 | 14.1 / 17.2 | 13.4 / 17.2 | 0 / 1.09 / 2.90 / **3.49** | 0.07 / **10.77** / 9.96 / 9.87 |

![Figure 3. EAGLE-3 serving on the A100. Left: TPOT p50 (line) and p99 (band) versus arrival rate. Middle and right: goodput at a 12 ms and a 16 ms TPOT SLO; the dotted line is the offered load.](results_final/fig_serving.png)

Speculation is what makes tight SLOs reachable: without it TPOT never drops below 14.6 ms, so goodput at any SLO of 14 ms or less is zero at every load. With speculation, *which* γ maximizes goodput depends on both load and SLO. At a 12 ms SLO the best γ moves from 2 (8 to 12 req/s) to 3 (16 req/s), and γ = 1 delivers less than half their goodput from 8 req/s up. At a 16 ms SLO and 16 req/s, γ = 1 is best (10.8 vs 9.9 req/s) because longer speculation widens the TPOT tail (p99 17.2 vs 16.0 ms). Our throughput-objective controllers choose γ = 2 for EAGLE-3 at every load (Section 5.5), which is within 3% of the best goodput in 31 of the 40 (rate, SLO) cells we measured (8 SLOs from 10 to 18 ms × 5 rates). Every miss is at 16 req/s or at the 10 ms SLO, and the largest is at 16 req/s with a 10 ms SLO, where γ = 3 delivers 1.41 req/s and γ = 2 delivers 0.82. A controller that optimizes goodput directly would need the tail of the TPOT distribution in its objective, not just mean throughput. We did not build one.

## 6 Analysis, Ablations, and Findings

### 6.1 What breaks is the missing overhead term, not the acceptance model

Table 6 also includes two ablations that change one component of the cost-model controller at a time. Replacing the geometric acceptance model with the measured per-position curve *without* an overhead term leaves the shortfall at 8.6% (EAGLE-3) and 15.8% (n-gram). Adding the fitted overhead to the *bias-corrected geometric* model drops it to 1.7% and 1.5%. The overhead term does the work; the acceptance model barely matters once it is present.

The fit (split A only) gives `c0 + c1·γ` = 1.6 ms + 2.4 ms/token for EAGLE-3. That is the EAGLE head's forward pass per drafted token, about 17% of a 14 ms decode step per token. For n-gram it is 6.3 ms + 3.9 ms/token, the CPU-side prompt-lookup proposer and its host-device synchronization. The pure roofline model sets the n-gram draft cost to zero ("a table lookup"). In reality n-gram adds up to 45% of a decode step just to propose, so it cannot pay off once the batch is large. This is the regime where our V100 FINDINGS had already noted that the controller "never predicts speculation should be turned off". The missing term is now measured rather than conjectured.

### 6.2 Estimator ablation

The acceptance input still matters for the simulator's online controller, where it shapes how fast the EWMA tracks drift. On hardware, vLLM's accepted/drafted fraction (0.50 for both drafters) is biased low relative to the alpha that reproduces the measured acceptance lengths (0.65 EAGLE-3, 0.64 n-gram), confirming the bias of Section 3.2. Correcting it moves cm-corrected toward *longer* speculation, which hurts here, because the model without overhead already over-values speculation. In simulation, online estimation under acceptance drift lowered the mean gamma (1.21 to 1.02) without a measurable goodput gain (2.03 ± 0.11 vs 2.06 ± 0.11 req/s), so we do not claim a benefit from online acceptance tracking.

### 6.3 What did not work

**Our pre-midterm A100 results do not survive a careful rerun.** That notebook reported EAGLE-3 gains of +110% at batch 1 and +68% at batch 64, n-gram helping at every load on the A100, and a feedback controller with 0.0% shortfall. With CUDA graphs on and realistic prompts, the EAGLE-3 gains are +62% and +5%, and n-gram loses 16% at batch 64. Three causes: (1) `enforce_eager` nearly doubled the per-step floor (26.8 vs 14.0 ms), so speculation was amortizing launch overhead rather than memory traffic; (2) six repetitive synthetic prompts ("repeat this sentence five times") inflated prompt-lookup acceptance; (3) the feedback learner was replayed over the same measured grid it was scored on, so 0.0% was guaranteed. We keep the code (`colab_feedback_cell.py`) but none of its numbers in this report.

**Static gamma 1 was the simulation's answer, not the hardware's.** The simulator's illustrative constants and e2e SLO made gamma 1 near optimal under saturation. On the A100 with EAGLE-3, gamma 1 is 14% short at small batch.

**Counting stream chunks as tokens.** Our first serving run reused a client that counted SSE chunks. With speculation a chunk carries several tokens, so speculative TPOT looked worse than no speculation (17.1 vs 14.6 ms at 2 req/s for γ = 1). Counting tokens gives 10.1 ms. Any serving benchmark of speculative decoding needs to count tokens.

**Exact gamma matching is a poor metric.** Several adjacent gammas sit within noise of each other (EAGLE-3 γ = 2 vs 3 at every batch), so we score by throughput shortfall instead.

### 6.4 Simulation versus hardware

The simulation predicted the qualitative result (the optimum shrinks with load, and long static settings lose under saturation), and the hardware confirms it on both GPUs. The simulation got two things wrong. First, it assumed a fixed acceptance of about 0.72 and a free n-gram drafter. Real per-position acceptance decays non-geometrically, and the drafter has a fixed per-step cost large enough to decide whether speculation pays at all. Second, its e2e goodput metric only bound under saturation, which made gamma 1 look universally safe. Across GPUs, the V100 (fp16, eager, synthetic prompts) and A100 (bf16, graphs, Alpaca) differ in too many factors to attribute differences to the GPU alone. We therefore drop the earlier claim that "whether to speculate depends on the GPU". Both show n-gram helping at batch 1 and hurting at batch 64.

## 7 Conclusion, Discussion, and Limitations

The best speculation length is a function of load, and how strongly it moves depends on the drafter. For n-gram on the A100 the right answer flips from "speculate four tokens" to "do not speculate", and only an adaptive policy avoids a 10 to 17% loss at some load. For EAGLE-3 the optimum is flat enough that γ = 2 works everywhere, but γ = 1 and γ = 4 are each 14 to 16% short somewhere, so the operator still has to find the right value. In both cases a cost-model controller fit on a handful of measurements matches the best achievable policy, *provided the model includes the per-step cost of speculation*. That term, not the acceptance model or its bias correction, was what our midterm controller was missing. Under a TPOT SLO the picture is richer than throughput alone: speculation is the only way to meet tight SLOs, and the goodput-optimal γ depends on the SLO as well as the load, because longer speculation lowers median TPOT but widens its tail. That is the case for making the controller goodput-aware in the literal sense, with tail latency in the objective.

Two methodological lessons cost us the most. First, measure with the engine configured as it would be in production: eager mode roughly halved decode speed and made speculation look far better than it is. Second, never score a learned policy on the data it learned from.

**Limitations.** (1) Adaptation is realized as a per-load gamma schedule chosen from measurements, not as per-step control inside a running engine. vLLM 0.11.0 fixes `num_speculative_tokens` at engine construction, and the proposer patch in `vllm_integration.py` (Tier 2) did not land. The serving "adaptive" row is therefore a reconstruction from static-gamma servers, not a live run. (2) We did not re-implement SmartSpec and make no comparative claim against it. (3) Hardware results use one model per GPU, greedy decoding, and 150–1,000 Alpaca prompts. Results for sampling, long contexts, or larger models may differ. (4) The A100 compute slope is small relative to measurement noise, so `t_flop` there is a loose estimate. (5) The V100 grid predates the held-out protocol (single run, synthetic prompts), so we use it only for qualitative cross-GPU comparison.

**Future work.** Land per-step gamma in the vLLM proposer, using the positional cost model as the decision rule and the feedback learner as a safety net; per-request gamma for heterogeneous acceptance; and a direct SmartSpec comparison on the same traces.

## 8 Team Member Contributions

| Member | Contributions |
|---|---|
| Vaishnavi Athrey Ramesh | Roofline cost model (`cost_model.py`); `AdaptiveController` and observed-trial estimator correction (`controller.py`); vLLM integration design (`vllm_integration.py`); V100 environment setup, calibration, grid, and policy comparison (`hw/setup_psc.sh`, `hw/step1`–`step6`); initial A100/EAGLE-3 notebook (`psd_hw.py`, `colab_feedback_cell.py`). |
| Aritra Raychaudhuri | Discrete-event serving simulator and e2e goodput metric (`simulator.py`); batch-only ablation and 5-seed experiments E1–E3 (`run_experiments.py`); final A100 runs with disjoint prompt splits, per-position acceptance, and the serving sweep (`hw/final_runs.py`); held-out evaluation and positional cost-model controller (`analysis_final.py`); final report and presentation. |

## References

[1] Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. ICML, 2023.

[2] C. Chen, S. Borgeaud, G. Irving, et al. Accelerating large language model decoding with speculative sampling. arXiv:2302.01318, 2023.

[3] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. ICML, 2024.

[4] W. Kwon, Z. Li, S. Zhuang, et al. Efficient memory management for large language model serving with PagedAttention. SOSP, 2023.

[5] S. Williams, A. Waterman, and D. Patterson. Roofline: An insightful visual performance model for multicore architectures. CACM 52(4), 2009.

[6] X. Liu, C. Daniel, L. Hu, W. Kwon, Z. Li, X. Mo, A. Cheung, Z. Deng, I. Stoica, and H. Zhang. Optimizing speculative decoding for serving large language models using goodput. arXiv:2406.14066, 2024.

[7] Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. arXiv:2503.01840, 2025.

[8] R. Taori, I. Gulrajani, T. Zhang, et al. Stanford Alpaca: An instruction-following LLaMA model. GitHub, 2023.
