"""
analysis_final.py -- non-circular policy evaluation for the final report.

Reads results_final/{grid_eagle,grid_ngram,serve_eagle}.csv and
calibration_a100.json (produced by hw/final_runs.py on an A100) and writes
tables + figures to results_final/.

Protocol (the fix for the earlier circular evaluation):
  every policy is FIT on prompt split A and SCORED on the disjoint split B.
  The per-load oracle is the best gamma on split B (unknowable in advance).

Policies:
  no-spec, static-g{k}
  cm-geometric  : roofline cost model + geometric acceptance, alpha from
                  vLLM's accepted/drafted fraction (the midterm's biased input)
  cm-corrected  : same, alpha recovered by inverting the mean acceptance
                  length (removes the normalization bias, Sec. 3.2)
  cm-positional : measured per-position acceptance curve instead of the
                  geometric assumption, plus a 2-parameter speculation-overhead
                  term fit on split A
  feedback      : model-free per-load epsilon-greedy learner trained on split-A
                  observations, its final choice scored on split B
"""
from __future__ import annotations

import csv, json, math, os, random, statistics as st
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = os.environ.get("RESULTS_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_final")
NICE = {"eagle": "EAGLE-3", "ngram": "n-gram"}


def xt(ax=None):
    ax = ax or plt.gca()
    ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])


# --------------------------------------------------------------------------
def load_grid(method):
    p = os.path.join(RES, f"grid_{method}.csv")
    if not os.path.exists(p):
        return []
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        r["gamma"] = int(r["gamma"]); r["batch"] = int(r["batch"]); r["rep"] = int(r["rep"])
        r["thr"] = float(r["throughput_tok_s"]); r["af"] = float(r["accept_fraction"])
        r["al"] = float(r["accept_length"])
        r["pp"] = [float(x) for x in r["per_pos_rate"].split(";")] if r.get("per_pos_rate") else []
    if method == "ngram" and not any(r["gamma"] == 0 for r in rows):
        rows += [r for r in load_grid("eagle") if r["gamma"] == 0]  # shared no-spec rows
    return rows


def agg(rows, split=None):
    d = defaultdict(list)
    for r in rows:
        if split is None or r["split"] == split:
            d[(r["gamma"], r["batch"])].append(r["thr"])
    return {k: (st.mean(v), st.pstdev(v) if len(v) > 1 else 0.0) for k, v in d.items()}


def calib():
    import glob
    c = json.load(open(sorted(glob.glob(os.path.join(RES, "calibration_*.json")))[0]))
    return c["t_mem_target"], max(c["t_flop_target"], 0.0), c


# --------------------------------------------------------------------------
def e_geom(alpha, g):
    if g == 0:
        return 1.0
    alpha = min(max(alpha, 1e-6), 0.999)
    return (1 - alpha ** (g + 1)) / (1 - alpha)


def invert_len(al, g):
    """alpha such that geometric E[tokens|alpha,g] == measured accept length."""
    lo, hi = 1e-6, 0.999
    for _ in range(60):
        m = (lo + hi) / 2
        if e_geom(m, g) < al:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def fit_policies(rows_A, gammas, batches, tm, tf):
    spec = [r for r in rows_A if r["gamma"] > 0]
    # acceptance statistics from split A only
    af = st.mean(r["af"] for r in spec)
    by_g = defaultdict(list)
    for r in spec:
        by_g[r["gamma"]].append(r["al"])
    alpha_corr = st.mean(invert_len(st.mean(v), g) for g, v in by_g.items())
    # positional expected tokens per step: E[g] = mean measured accept length at g
    e_pos = {0: 1.0}
    for g in gammas:
        if g > 0:
            e_pos[g] = st.mean(by_g[g]) if g in by_g else e_geom(alpha_corr, g)
    # overhead fit on split A: step_time = tm + tf*B*(g+1) + c0*[g>0] + c1*g
    X, y = [], []
    for r in rows_A:
        e = e_pos[r["gamma"]]
        step = r["batch"] * e / r["thr"]
        resid = step - (tm + tf * r["batch"] * (r["gamma"] + 1))
        X.append([1.0 if r["gamma"] > 0 else 0.0, float(r["gamma"])]); y.append(resid)
    X = np.array(X); y = np.array(y)
    # intercept for no-spec rows absorbs calibration offset
    Xf = np.hstack([np.ones((len(X), 1)), X])
    coef, *_ = np.linalg.lstsq(Xf, y, rcond=None)
    c_base, c0, c1 = coef

    def cost_roof(B, g):
        return tm + tf * B * (g + 1)

    def cost_full(B, g):
        return tm + c_base + tf * B * (g + 1) + (c0 if g > 0 else 0) + c1 * g

    def pick(score):
        return {B: max(gammas, key=lambda g: score(B, g)) for B in batches}

    pols = {
        "cm-geometric": pick(lambda B, g: e_geom(af, g) / cost_roof(B, g)),
        "cm-corrected": pick(lambda B, g: e_geom(alpha_corr, g) / cost_roof(B, g)),
        "cm-positional": pick(lambda B, g: e_pos[g] / cost_full(B, g)),
        # ablations: which of the two fixes matters?
        "abl: positional, no overhead": pick(lambda B, g: e_pos[g] / cost_roof(B, g)),
        "abl: corrected + overhead": pick(lambda B, g: e_geom(alpha_corr, g) / cost_full(B, g)),
    }
    info = {"alpha_vllm_fraction": af, "alpha_corrected": alpha_corr,
            "E_tokens_by_gamma": e_pos, "overhead_c_base_ms": c_base * 1e3,
            "overhead_c0_ms": c0 * 1e3, "overhead_c1_ms_per_tok": c1 * 1e3}
    return pols, info


def feedback(rows_A, gammas, batches, rounds=40, explore=2, eps=0.1, seed=0):
    """Online learner replayed on split-A observations (sampled with
    replacement from the measured reps). Returns final choice per batch and
    the throughput it achieved while learning, relative to the A-oracle."""
    rng = random.Random(seed)
    obs = defaultdict(list)
    for r in rows_A:
        obs[(r["gamma"], r["batch"])].append(r["thr"])
    meanA = {k: st.mean(v) for k, v in obs.items()}
    cnt = {B: {g: 0 for g in gammas} for B in batches}
    mu = {B: {g: 0.0 for g in gammas} for B in batches}
    got = orc = 0.0
    stream = [B for B in batches for _ in range(rounds)]
    rng.shuffle(stream)
    for B in stream:
        under = [g for g in gammas if cnt[B][g] < explore]
        g = rng.choice(under) if under else (rng.choice(gammas) if rng.random() < eps
                                             else max(gammas, key=lambda x: mu[B][x]))
        x = rng.choice(obs[(g, B)])
        cnt[B][g] += 1; mu[B][g] += (x - mu[B][g]) / cnt[B][g]
        got += meanA[(g, B)]; orc += max(meanA[(gg, B)] for gg in gammas)
    return {B: max(gammas, key=lambda x: mu[B][x]) for B in batches}, 100 * got / orc


REF = "reference: fit-split argmax"
N_FB_SEEDS = 100


def evaluate(method, fit="A", test="B"):
    """Fit every learned policy on prompt split `fit`, score on split `test`."""
    rows = load_grid(method)
    if not rows:
        return None
    tm, tf, _ = calib()
    gammas = sorted({r["gamma"] for r in rows}); batches = sorted({r["batch"] for r in rows})
    F = [r for r in rows if r["split"] == fit]
    Tm = agg(rows, test)
    allm = agg(rows)
    oracle = {B: max(gammas, key=lambda g: Tm[(g, B)][0]) for B in batches}
    pols = {("no-spec" if g == 0 else f"static-g{g}"): {B: g for B in batches} for g in gammas}
    fitted, info = fit_policies(F, gammas, batches, tm, tf)
    pols.update(fitted)
    fb, learn_pct = feedback(F, gammas, batches, seed=0)
    pols["feedback"] = fb
    # Reference policy: argmax on the fit split, applied to the test split.
    # NOT an upper bound: a model-based policy can beat it when split noise
    # misleads the per-cell argmax.
    Fm = agg(rows, fit)
    pols[REF] = {B: max(gammas, key=lambda g: Fm[(g, B)][0]) for B in batches}

    def shortfalls(choice):
        return {B: 100 * (Tm[(oracle[B], B)][0] - Tm[(choice[B], B)][0]) / Tm[(oracle[B], B)][0]
                for B in batches}
    res = {}
    for name, ch in pols.items():
        sf = shortfalls(ch)
        res[name] = {"worst": max(sf.values()), "mean": st.mean(sf.values()), "choice": ch}
    # feedback learner over many replay seeds (its result is seed-sensitive)
    fbw = sorted(max(shortfalls(feedback(F, gammas, batches, seed=k)[0]).values())
                 for k in range(N_FB_SEEDS))
    fb_seeds = {"n": N_FB_SEEDS, "median": st.median(fbw), "min": fbw[0], "max": fbw[-1],
                "p10": fbw[int(.1 * N_FB_SEEDS)], "p90": fbw[int(.9 * N_FB_SEEDS) - 1],
                "frac_le_3pct": sum(x <= 3.0 for x in fbw) / N_FB_SEEDS}
    rel = [Tm[k][1] / Tm[k][0] for k in Tm if Tm[k][0] > 0]
    out = {"method": method, "fit": fit, "test": test, "gammas": gammas, "batches": batches,
           "oracle_test": oracle, "policies": res, "fit_info": info,
           "feedback_learning_pct": learn_pct, "feedback_seeds": fb_seeds,
           "noise_rel_std_pct": 100 * st.mean(rel),
           "thr_all": {f"{g},{b}": allm[(g, b)] for g, b in allm},
           "gain_vs_nospec": {B: 100 * (max(allm[(g, B)][0] for g in gammas) / allm[(0, B)][0] - 1)
                              for B in batches},
           "per_pos": per_pos_curve(F)}
    return out


def per_pos_curve(A):
    best = [r for r in A if r["pp"]]
    if not best:
        return []
    gmax = max(r["gamma"] for r in best)
    pps = [r["pp"] for r in best if r["gamma"] == gmax]
    return [st.mean(p[i] for p in pps) for i in range(len(pps[0]))]


# --------------------------------------------------------------------------
def plot_throughput(ev, path):
    plt.figure(figsize=(6.4, 3.6))
    for g in ev["gammas"]:
        xs = ev["batches"]
        ys = [ev["thr_all"][f"{g},{b}"][0] for b in xs]
        es = [ev["thr_all"][f"{g},{b}"][1] for b in xs]
        plt.errorbar(xs, ys, yerr=es, marker="o", ms=3, capsize=2,
                     label="no-spec" if g == 0 else f"γ={g}")
    plt.yscale("log"); xt()
    plt.xlabel("batch size"); plt.ylabel("throughput (tok/s)")
    plt.title(f"{NICE[ev['method']]} on A100, Qwen3-8B (mean ± std, 4 runs)")
    plt.legend(fontsize=8, ncol=2); plt.grid(alpha=.3); plt.tight_layout()
    plt.savefig(path, dpi=160); plt.close()


def plot_relative(ev, path):
    """throughput of each gamma relative to no-spec, per batch."""
    plt.figure(figsize=(6.4, 3.4))
    xs = ev["batches"]
    for g in ev["gammas"]:
        if g == 0:
            continue
        ys = [ev["thr_all"][f"{g},{b}"][0] / ev["thr_all"][f"0,{b}"][0] for b in xs]
        plt.plot(xs, ys, marker="o", ms=3, label=f"γ={g}")
    plt.axhline(1, color="k", lw=.8, ls="--")
    xt(); plt.xlabel("batch size"); plt.ylabel("speedup vs no-spec")
    plt.title(f"{NICE[ev['method']]} on A100: speedup over no-spec vs load"); plt.legend(fontsize=8)
    plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(path, dpi=160); plt.close()


def plot_rel_pair(evs, path):
    fig, axes = plt.subplots(1, len(evs), figsize=(10, 3.4), sharey=True)
    for ax, ev in zip(np.atleast_1d(axes), evs):
        xs = ev["batches"]
        for g in ev["gammas"]:
            if g == 0:
                continue
            ys = [ev["thr_all"][f"{g},{b}"][0] / ev["thr_all"][f"0,{b}"][0] for b in xs]
            ax.plot(xs, ys, marker="o", ms=3, label=f"γ={g}")
        ax.axhline(1, color="k", lw=.8, ls="--"); xt(ax)
        ax.set_xlabel("batch size"); ax.set_title(f"{NICE[ev['method']]} (A100, Qwen3-8B)")
        ax.grid(alpha=.3)
    np.atleast_1d(axes)[0].set_ylabel("throughput / no-spec"); np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


LABEL = {"no-spec": "no-spec", "static-g1": "static γ=1", "static-g2": "static γ=2",
         "static-g3": "static γ=3", "static-g4": "static γ=4",
         "cm-geometric": "roofline, raw α", "cm-corrected": "roofline, corrected α",
         "abl: positional, no overhead": "roofline, positional E",
         "abl: corrected + overhead": "corrected α + overhead",
         "cm-positional": "positional E + overhead", "feedback": "feedback (seed 0)",
         REF: "reference (fit argmax)"}


def plot_ablation(evs_all, path):
    """One change at a time, both split directions, both drafters."""
    names = ["cm-corrected", "abl: positional, no overhead", "abl: corrected + overhead",
             "cm-positional"]
    colors = ["#b0b7c3", "#8a94a6", "#2f6fdd", "#1b4fa8"]
    cases = [(e["method"], e["fit"], e["test"]) for e in evs_all]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        vals = [e["policies"][n]["worst"] for e in evs_all]
        bars = ax.bar(np.arange(len(cases)) + j * w, vals, w, color=colors[j], label=LABEL[n])
        for b_, v in zip(bars, vals):
            ax.text(b_.get_x() + b_.get_width() / 2, v + 0.3, f"{v:.1f}", ha="center", fontsize=7)
    best_fixed = [min(e["policies"][k]["worst"] for k in e["policies"] if k.startswith("static") or k == "no-spec")
                  for e in evs_all]
    for i, v in enumerate(best_fixed):
        ax.hlines(v, i - 0.05, i + 0.8 - 0.05, colors="k", linestyles=":", lw=1)
    ax.set_xticks(np.arange(len(cases)) + w * (len(names) - 1) / 2)
    ax.set_xticklabels([f"{NICE[m]}\nfit {f} → test {t}" for m, f, t in cases], fontsize=8)
    ax.set_ylabel("held-out worst-case shortfall (%)")
    ax.set_title("Adding the inferred overhead term is what fixes the controller (dotted: best fixed γ)", fontsize=9)
    ax.legend(fontsize=7.5, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=.3)
    ax.set_ylim(0, max(e["policies"]["cm-corrected"]["worst"] for e in evs_all) * 1.25)
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_shortfall(evs, path):
    names = ["no-spec"] + [n for n in evs[0]["policies"] if n.startswith("static")] + \
            ["cm-geometric", "cm-corrected", "abl: corrected + overhead", "cm-positional", "feedback", REF]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / len(evs)
    for i, ev in enumerate(evs):
        vals = [ev["policies"][n]["worst"] if n in ev["policies"] else np.nan for n in names]
        ax.bar(np.arange(len(names)) + i * w, vals, w, label=NICE[ev["method"]])
    ax.set_xticks(np.arange(len(names)) + w * (len(evs) - 1) / 2)
    ax.set_xticklabels([LABEL.get(n, n) for n in names], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("worst-case shortfall on split B (%)")
    ax.set_title("Held-out policy comparison (fit on split A, scored on split B)")
    ax.legend(); ax.grid(axis="y", alpha=.3); fig.tight_layout(); fig.savefig(path, dpi=160)
    plt.close(fig)


# --------------------------------------------------------------------------
def serve_analysis(ev_eagle=None):
    """Reads serve_eagle_summary.csv (per gamma x rate: TPOT percentiles and
    goodput at several TPOT SLOs, computed from per-request TPOTs that count
    tokens, not stream chunks)."""
    p = os.path.join(RES, "serve_eagle_summary.csv")
    if not os.path.exists(p):
        return None
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k in list(r):
            r[k] = float(r[k])
    gammas = sorted({int(r["gamma"]) for r in rows}); rates = sorted({r["rate"] for r in rows})
    slos = sorted(int(k[4:]) for k in rows[0] if k.startswith("good"))
    best = {}
    for slo in slos:
        for lam in rates:
            rr = [r for r in rows if r["rate"] == lam]
            m = max(r[f"good{slo}"] for r in rr)
            best[(slo, lam)] = [int(r["gamma"]) for r in rr if m > 0 and r[f"good{slo}"] >= 0.97 * m]
    return {"rows": rows, "gammas": gammas, "rates": rates, "slos": slos, "best": best}


def plot_serving(sv, path):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    ax = axes[0]
    for g in sv["gammas"]:
        rr = [r for r in sv["rows"] if r["gamma"] == g]
        ax.plot([r["rate"] for r in rr], [r["p50_ms"] for r in rr], marker="o", ms=3,
                label="no-spec" if g == 0 else f"γ={g}")
        ax.fill_between([r["rate"] for r in rr], [r["p50_ms"] for r in rr],
                        [r["p99_ms"] for r in rr], alpha=.12)
    ax.set_xlabel("arrival rate (req/s)"); ax.set_ylabel("TPOT (ms), p50 line, p99 band")
    ax.set_title("Per-token latency"); ax.legend(fontsize=7); ax.grid(alpha=.3)
    for ax, slo in zip(axes[1:], (12, 16)):
        for g in sv["gammas"]:
            rr = [r for r in sv["rows"] if r["gamma"] == g]
            ax.plot([r["rate"] for r in rr], [r[f"good{slo}"] for r in rr], marker="o", ms=3,
                    label="no-spec" if g == 0 else f"γ={g}")
        ax.plot(sv["rates"], sv["rates"], "k:", lw=.8)
        ax.set_xlabel("arrival rate (req/s)"); ax.set_ylabel("goodput (req/s)")
        ax.set_title(f"Goodput, TPOT SLO {slo} ms"); ax.grid(alpha=.3)
    fig.suptitle("EAGLE-3 serving on A100, Poisson arrivals, 150 Alpaca requests per point", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def main():
    evs = [e for e in (evaluate("eagle"), evaluate("ngram")) if e]
    swapped = [e for e in (evaluate("eagle", "B", "A"), evaluate("ngram", "B", "A")) if e]
    for ev in evs + swapped:
        if ev["fit"] == "A":
            plot_throughput(ev, os.path.join(RES, f"fig_thr_{ev['method']}.png"))
            plot_relative(ev, os.path.join(RES, f"fig_rel_{ev['method']}.png"))
        print(f"\n=== {ev['method']}  fit={ev['fit']} test={ev['test']} === "
              f"noise {ev['noise_rel_std_pct']:.1f}%")
        print("fit info:", json.dumps(ev["fit_info"], default=float))
        fs = ev["feedback_seeds"]
        print(f"feedback over {fs['n']} seeds: median {fs['median']:.2f}  range "
              f"{fs['min']:.2f}-{fs['max']:.2f}  share<=3%: {fs['frac_le_3pct']:.2f}")
        for n, r in sorted(ev["policies"].items(), key=lambda x: x[1]["worst"]):
            print(f"  {n:>34}: worst {r['worst']:5.2f}%  mean {r['mean']:5.2f}%")
    if evs:
        plot_shortfall(evs, os.path.join(RES, "fig_shortfall.png"))
        plot_rel_pair(evs, os.path.join(RES, "fig_rel_pair.png"))
        plot_ablation(sorted(evs + swapped, key=lambda e: (e["method"] != "eagle", e["fit"])), os.path.join(RES, "fig_ablation.png"))
    sv = serve_analysis()
    if sv:
        plot_serving(sv, os.path.join(RES, "fig_serving.png"))
        print("\n=== serving (eagle): gammas within 3% of best goodput ===")
        for slo in sv["slos"]:
            print(f"  SLO {slo} ms:", {lam: sv["best"][(slo, lam)] for lam in sv["rates"]})
        sv = {k: v for k, v in sv.items() if k != "best"}
    json.dump({"evals": evs, "evals_swapped": swapped, "serve": sv}, open(os.path.join(RES, "summary.json"), "w"),
              indent=1, default=lambda o: o if not isinstance(o, (np.floating,)) else float(o))


if __name__ == "__main__":
    main()
