"""
sim_adaptive_serving.py
-----------------------
End-to-end adaptive serving experiment in the discrete-event simulator,
calibrated to the A100 n-gram measurements, that carries the report's main
finding (the fixed per-step speculation overhead) into a *serving* setting.

Why this experiment exists
--------------------------
The hardware serving sweep (Section 5) runs fixed-gamma servers only: vLLM
0.11.0 fixes num_speculative_tokens at engine construction, so we could not run
a per-step adaptive server on the GPU. This script runs that adaptive server in
simulation instead. It is NOT the authors' SmartSpec/TurboSpec code and not a
GPU measurement; it is a controlled, reproducible ablation of the one modeling
term our offline study isolates, now under Poisson load with queueing.

Setup
-----
* True timing (what advances the simulator clock): the calibrated A100 roofline
  PLUS the measured per-step overhead  c0*[g>0] + c1*g  (cost_model.c0_spec,
  c1_spec), fit on n-gram split A by analysis_final.fit_policies.
* Policies differ only in the latency model they *believe* when choosing gamma:
  - "adaptive (overhead-aware)"  -- ours: belief = true timing (knows c0,c1).
  - "adaptive (roofline belief)" -- a SmartSpec-style per-step goodput
    controller (acceptance estimate + a batch-latency model) whose model omits
    the fixed per-step overhead. This is the configuration our ablation targets;
    SmartSpec/TurboSpec profile batch latency and could in principle capture the
    overhead, so this is an ablation of the modeling term, not a verdict on
    their systems.
  - static-g1/2/3, no-spec, and the (unrealizable) per-step oracle.
Both adaptive controllers are the unmodified controller.AdaptiveController; only
their cost-model belief differs. Everything runs on CPU.
"""
from __future__ import annotations
import csv
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import analysis_final as af
from cost_model import HardwareModel
from controller import StaticPolicy, NoSpecPolicy, AdaptiveController, OraclePolicy
from simulator import WorkloadConfig, simulate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_final")
GAMMA_MAX = 4                      # A100 grid is gamma in {0..4}
LAMBDAS = [10, 20, 40, 60, 90, 120]
SLO = 0.030                        # e2e normalized-latency SLO (s/token)
SEEDS = list(range(12))
NREQ = 1000


def calibrated_models():
    """A100 n-gram: roofline constants + per-step overhead fit on split A."""
    tm, tf, _ = af.calib()
    rows = af.load_grid("ngram")
    gammas = sorted({r["gamma"] for r in rows}); batches = sorted({r["batch"] for r in rows})
    _, info = af.fit_policies([r for r in rows if r["split"] == "A"], gammas, batches, tm, tf)
    c0 = info["overhead_c0_ms"] / 1e3
    c1 = info["overhead_c1_ms_per_tok"] / 1e3
    # draft cost is folded into the overhead term on the A100 fit, so zero it.
    common = dict(t_mem_target=tm, t_flop_target=tf, t_mem_draft=0.0, t_flop_draft=0.0)
    hw_true = HardwareModel(c0_spec=c0, c1_spec=c1, **common)      # clock + ours
    hw_roof = HardwareModel(c0_spec=0.0, c1_spec=0.0, **common)    # SmartSpec-style belief
    return hw_true, hw_roof, (c0, c1)


def make_policies(hw_true, hw_roof):
    def _named(p, name):
        p.name = name
        return p
    return {
        "no-spec": lambda: NoSpecPolicy(),
        "static-g1": lambda: StaticPolicy(1),
        "static-g2": lambda: StaticPolicy(2),
        "static-g3": lambda: StaticPolicy(3),
        "adaptive (roofline belief)": lambda: _named(
            AdaptiveController(hw_roof, gamma_max=GAMMA_MAX), "adaptive (roofline belief)"),
        "adaptive (overhead-aware)": lambda: _named(
            AdaptiveController(hw_true, gamma_max=GAMMA_MAX), "adaptive (overhead-aware)"),
        "oracle": lambda: OraclePolicy(hw_true, gamma_max=GAMMA_MAX),
    }


def main():
    hw_true, hw_roof, (c0, c1) = calibrated_models()
    policies = make_policies(hw_true, hw_roof)
    print(f"calibrated A100 n-gram: per-step overhead c0={c0*1e3:.1f} ms, c1={c1*1e3:.1f} ms/token")
    print(f"SLO={int(SLO*1e3)} ms/token, {len(SEEDS)} seeds, {NREQ} requests/run")

    # agg[name][lam] = dict(thr_mean, thr_std, gp_mean, gp_std, gamma_mean)
    agg = {n: {} for n in policies}
    for name, make in policies.items():
        for lam in LAMBDAS:
            thr, gp, gm = [], [], []
            for sd in SEEDS:
                cfg = WorkloadConfig(n_requests=NREQ, lam=lam, seed=sd)
                r = simulate(make(), cfg, hw_true, max_batch=64, slo_tpot=SLO)
                thr.append(r.throughput); gp.append(r.goodput_e2e); gm.append(r.mean_gamma)
            agg[name][lam] = dict(thr_mean=st.mean(thr), thr_std=st.pstdev(thr),
                                  gp_mean=st.mean(gp), gp_std=st.pstdev(gp),
                                  gamma_mean=st.mean(gm))

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "sim_adaptive_serving.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slo_s", "policy", "lambda", "throughput_mean", "throughput_std",
                    "goodput_e2e_mean", "goodput_e2e_std", "mean_gamma", "n_seeds"])
        for name in policies:
            for lam in LAMBDAS:
                a = agg[name][lam]
                w.writerow([SLO, name, lam, round(a["thr_mean"], 1), round(a["thr_std"], 1),
                            round(a["gp_mean"], 2), round(a["gp_std"], 2),
                            round(a["gamma_mean"], 2), len(SEEDS)])

    # figure: throughput (left) and e2e goodput (right) vs arrival rate
    styles = {"no-spec": ("#999999", ":"), "static-g1": ("#8bbf9f", "--"),
              "static-g2": ("#59a14f", "--"), "static-g3": ("#2f6b3a", "--"),
              "adaptive (roofline belief)": ("#e15759", "-"),
              "adaptive (overhead-aware)": ("#1b4fa8", "-"), "oracle": ("#222222", "-")}
    fig, ax = plt.subplots(1, 2, figsize=(10.0, 3.6))
    for name in policies:
        col, ls = styles[name]
        lw = 2.4 if name.startswith("adaptive") else 1.3
        for k, key in enumerate(("thr_mean", "gp_mean")):
            ek = "thr_std" if k == 0 else "gp_std"
            ys = [agg[name][x][key] for x in LAMBDAS]
            es = [agg[name][x][ek] for x in LAMBDAS]
            ax[k].errorbar(LAMBDAS, ys, yerr=es, color=col, ls=ls, lw=lw,
                           marker="o", ms=3, label=name)
    ax[0].set_title("throughput", fontsize=9); ax[0].set_ylabel("tokens/s")
    ax[1].set_title(f"end-to-end goodput, SLO = {int(SLO*1e3)} ms/token", fontsize=9)
    ax[1].set_ylabel("goodput (req/s under SLO)")
    for a in ax:
        a.set_xlabel(r"arrival rate $\lambda$ (req/s)"); a.grid(alpha=0.25)
    ax[1].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_sim_adaptive.png"), dpi=150)

    # summary: worst-case goodput shortfall vs the per-step oracle
    print(f"\n== e2e goodput shortfall vs per-step oracle (worst over lambda), %, "
          f"{len(SEEDS)} seeds ==")
    orc = {x: agg["oracle"][x]["gp_mean"] for x in LAMBDAS}
    for name in policies:
        if name == "oracle":
            continue
        worst = max(100 * (orc[x] - agg[name][x]["gp_mean"]) / orc[x]
                    for x in LAMBDAS if orc[x] > 0)
        peak = max(agg[name][x]["gp_mean"] for x in LAMBDAS)
        print(f"   {name:30s} worst shortfall {worst:5.1f}%   peak goodput {peak:5.1f} req/s")


if __name__ == "__main__":
    main()
