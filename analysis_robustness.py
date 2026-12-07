"""
analysis_robustness.py -- how solid is the headline (inferred overhead fixes
the roofline controller)?

1. Bootstrap CIs: resample the runs inside every (split, gamma, batch) cell
   with replacement, refit every policy on the fit split, rescore on the test
   split, 2,000 times. Report the 95% interval of the worst-case shortfall.
2. Batch extrapolation: fit the overhead on batch <= 16 only (split A), score
   the controller on batch 32 and 64 (split B), where it never saw data.
3. V100 replication: the midterm V100 n-gram grid (single run, synthetic
   prompts) with leave-one-batch-out: fit the overhead on all other batch
   sizes, pick gamma for the held-out batch, score against that batch's best.

Writes results_final/robustness.json and prints a summary.
"""
import csv
import json
import os
import random
import statistics as st
from collections import defaultdict

import analysis_final as af

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results_final", "robustness.json")
POL = {"cm-corrected": "roofline, corrected α",
       "abl: positional, no overhead": "roofline, positional E",
       "abl: corrected + overhead": "corrected α + overhead",
       "cm-positional": "positional E + overhead"}
N_BOOT = 2000


def mean_table(rows):
    d = defaultdict(list)
    for r in rows:
        d[(r["gamma"], r["batch"])].append(r["thr"])
    return {k: st.mean(v) for k, v in d.items()}


# --- exploratory batch-scaled overhead: c_base + c0*[g>0] + c1*g + c2*B*[g>0] ---
# Added after we saw the constant term fail on the V100 (Sec 6.2), so it is
# fit/scored exactly like cm-positional ("positional E + overhead") but with the
# extra batch-scaled feature. With c2 dropped it reproduces the constant model.
def _e_pos_alpha(rows, gammas):
    spec = [r for r in rows if r["gamma"] > 0]
    by_g = defaultdict(list)
    for r in spec:
        by_g[r["gamma"]].append(r["al"])
    alpha = st.mean(af.invert_len(st.mean(v), g) for g, v in by_g.items())
    e = {0: 1.0}
    for g in gammas:
        if g > 0:
            e[g] = st.mean(by_g[g]) if g in by_g else af.e_geom(alpha, g)
    return e, alpha


def _fit_overhead(rows, tm, tf, e_pos, batch_scaled):
    import numpy as np
    X, y = [], []
    for r in rows:
        step = r["batch"] * e_pos[r["gamma"]] / r["thr"]
        resid = step - (tm + tf * r["batch"] * (r["gamma"] + 1))
        f = [1.0, 1.0 if r["gamma"] > 0 else 0.0, float(r["gamma"])]
        if batch_scaled:
            f.append(r["batch"] * (1.0 if r["gamma"] > 0 else 0.0))
        X.append(f); y.append(resid)
    coef, *_ = np.linalg.lstsq(np.array(X), np.array(y), rcond=None)
    return coef


def _cost_bs(tm, tf, coef, B, g):
    cb, c0, c1 = coef[0], coef[1], coef[2]
    c2 = coef[3] if len(coef) > 3 else 0.0
    return tm + cb + tf * B * (g + 1) + (c0 if g > 0 else 0) + c1 * g + (c2 * B if g > 0 else 0)


def _bs_worst(fit, test_T, gammas, batches, tm, tf, batch_scaled):
    """Fit overhead on `fit` rows, pick gamma per batch, score worst-case
    shortfall against the per-batch best in throughput table `test_T`."""
    e, _ = _e_pos_alpha(fit, gammas)
    coef = _fit_overhead(fit, tm, tf, e, batch_scaled)
    worst = 0.0
    for B in batches:
        best = max(test_T[(g, B)] for g in gammas)
        gp = max(gammas, key=lambda g: e[g] / _cost_bs(tm, tf, coef, B, g))
        worst = max(worst, 100 * (best - test_T[(gp, B)]) / best)
    return worst, coef


def worst_shortfalls(fit_rows, test_rows, gammas, batches, tm, tf, test_batches=None):
    pols, info = af.fit_policies(fit_rows, gammas, batches, tm, tf)
    T = mean_table(test_rows)
    tb = test_batches or batches
    best = {B: max(T[(g, B)] for g in gammas) for B in tb}
    out = {}
    for name in POL:
        out[name] = max(100 * (best[B] - T[(pols[name][B], B)]) / best[B] for B in tb)
    fixed = []
    for g in gammas:
        fixed.append(max(100 * (best[B] - T[(g, B)]) / best[B] for B in tb))
    out["best fixed"] = min(fixed)
    return out, info


def resample(rows, rng):
    cells = defaultdict(list)
    for r in rows:
        cells[(r["split"], r["gamma"], r["batch"])].append(r)
    out = []
    for v in cells.values():
        out += [rng.choice(v) for _ in v]
    return out


def bootstrap(method, fit, test, tm, tf, seed=0):
    rows = af.load_grid(method)
    gammas = sorted({r["gamma"] for r in rows}); batches = sorted({r["batch"] for r in rows})
    rng = random.Random(seed)
    acc = defaultdict(list)
    for _ in range(N_BOOT):
        rr = resample(rows, rng)
        w, _ = worst_shortfalls([r for r in rr if r["split"] == fit], [r for r in rr if r["split"] == test],
                                gammas, batches, tm, tf)
        for k, v in w.items():
            acc[k].append(v)
    point, _ = worst_shortfalls([r for r in rows if r["split"] == fit], [r for r in rows if r["split"] == test],
                                gammas, batches, tm, tf)
    res = {}
    for k, v in acc.items():
        s = sorted(v)  # percentiles from a sorted COPY; keep acc[k] in resample
        res[k] = {"point": point[k], "lo": s[int(0.025 * N_BOOT)], "hi": s[int(0.975 * N_BOOT) - 1]}
    # how often does adding overhead beat the same model without it? These two
    # lists stay in resample order (acc[k] is never sorted in place), so a[i]
    # and b[i] are the SAME bootstrap resample -- a proper paired comparison.
    gain = [a - b for a, b in zip(acc["cm-corrected"], acc["abl: corrected + overhead"])]
    res["p_overhead_helps"] = sum(x > 0 for x in gain) / N_BOOT
    return res


def extrapolate(method, tm, tf):
    rows = af.load_grid(method)
    gammas = sorted({r["gamma"] for r in rows}); batches = sorted({r["batch"] for r in rows})
    fit = [r for r in rows if r["split"] == "A" and r["batch"] <= 16]
    test = [r for r in rows if r["split"] == "B"]
    w, info = worst_shortfalls(fit, test, gammas, batches, tm, tf, test_batches=[32, 64])
    return {"worst_on_32_64": w, "overhead_ms": [info["overhead_c0_ms"], info["overhead_c1_ms_per_tok"]]}


def v100_lobo():
    """Leave-one-batch-out on the V100 n-gram grid (one run per cell)."""
    p = os.path.join(ROOT, "results_hw", "step4_grid.csv")
    cal = json.load(open(os.path.join(ROOT, "results_hw", "calibrated_constants.json")))
    c = cal.get("constants", cal)
    tm = c["t_mem_target"]; tf = c["t_flop_target"]
    rows = []
    for r in csv.DictReader(open(p)):
        rows.append({"gamma": int(r["gamma"]), "batch": int(r["batch"]), "split": "A", "rep": 0,
                     "thr": float(r["throughput_tok_s"]), "af": float(r["accept_fraction"]),
                     "al": float(r["accept_length"]), "pp": []})
    gammas = sorted({r["gamma"] for r in rows}); batches = sorted({r["batch"] for r in rows})
    T = mean_table(rows)
    short = {k: [] for k in POL}
    short["best fixed"] = []
    picks = defaultdict(dict)
    for hold in batches:
        fit = [r for r in rows if r["batch"] != hold]
        pols, _ = af.fit_policies(fit, gammas, batches, tm, tf)
        best = max(T[(g, hold)] for g in gammas)
        for k in POL:
            short[k].append(100 * (best - T[(pols[k][hold], hold)]) / best)
            picks[k][hold] = pols[k][hold]
    fixed = [max(100 * (max(T[(g2, B)] for g2 in gammas) - T[(g, B)]) / max(T[(g2, B)] for g2 in gammas)
                 for B in batches) for g in gammas]
    out = {k: max(v) for k, v in short.items() if v}
    out["best fixed"] = min(fixed)
    out["picks"] = picks
    out["oracle"] = {B: max(gammas, key=lambda g: T[(g, B)]) for B in batches}
    out["t_mem_ms"] = tm * 1e3; out["t_flop_ms"] = tf * 1e3
    # exploratory batch-scaled overhead (Sec 6.2): the constant term under-prices
    # speculation at large batch here, so leave-one-batch-out on the batch-scaled
    # model should recover most of the loss.
    bs_short, bs_picks = [], {}
    for hold in batches:
        fit = [r for r in rows if r["batch"] != hold]
        w, _ = _bs_worst(fit, T, gammas, [hold], tm, tf, True)
        bs_short.append(w)
    out["constant overhead"] = max(short["cm-positional"])  # == 15.5, for contrast
    out["batch-scaled overhead"] = max(bs_short)
    coef = _fit_overhead(rows, tm, tf, _e_pos_alpha(rows, gammas)[0], True)
    cb, c0, c1, c2 = (x * 1e3 for x in coef)
    lo, hi = min(batches), max(batches)
    out["bs_spec_overhead_g1_ms"] = {lo: c0 + c1 + c2 * lo, hi: c0 + c1 + c2 * hi}
    return out


def a100_batch_scaled(method, fit, test, tm, tf):
    """Constant vs batch-scaled overhead, held-out split, for the report's A100
    n-gram B->A line. Numerator and fit mirror cm-positional."""
    rows = af.load_grid(method)
    gammas = sorted({r["gamma"] for r in rows}); batches = sorted({r["batch"] for r in rows})
    T = mean_table([r for r in rows if r["split"] == test])
    fr = [r for r in rows if r["split"] == fit]
    const, _ = _bs_worst(fr, T, gammas, batches, tm, tf, False)
    scaled, _ = _bs_worst(fr, T, gammas, batches, tm, tf, True)
    return {"constant": const, "batch-scaled": scaled}


def main():
    tm, tf, _ = af.calib()
    res = {"bootstrap": {}, "extrapolation": {}}
    for m in ("eagle", "ngram"):
        for fit, test in (("A", "B"), ("B", "A")):
            res["bootstrap"][f"{m} {fit}->{test}"] = bootstrap(m, fit, test, tm, tf)
        res["extrapolation"][m] = extrapolate(m, tm, tf)
    res["v100_lobo"] = v100_lobo()
    res["batch_scaled_a100"] = {f"ngram {f}->{t}": a100_batch_scaled("ngram", f, t, tm, tf)
                                for f, t in (("B", "A"), ("A", "B"))}
    json.dump(res, open(OUT, "w"), indent=1, default=float)
    print("== bootstrap 95% CI of worst-case shortfall (%), 2000 resamples ==")
    for case, r in res["bootstrap"].items():
        line = "  ".join(f"{POL.get(k, k)} {v['point']:.1f} [{v['lo']:.1f}, {v['hi']:.1f}]"
                         for k, v in r.items() if isinstance(v, dict))
        print(f"{case}: {line}  P(overhead helps)={r['p_overhead_helps']:.3f}")
    print("== extrapolation: fit batch<=16 on A, score batch 32,64 on B ==")
    for m, r in res["extrapolation"].items():
        print(m, {POL.get(k, k): round(v, 1) for k, v in r["worst_on_32_64"].items()}, "overhead", [round(x, 2) for x in r["overhead_ms"]])
    print("== V100 n-gram, leave-one-batch-out ==")
    v = res["v100_lobo"]
    print({POL.get(k, k): round(v[k], 1) for k in list(POL) + ["best fixed"]})
    print("oracle", v["oracle"]); print("picks corrected+overhead", v["picks"]["abl: corrected + overhead"])
    g1 = v["bs_spec_overhead_g1_ms"]
    print(f"   batch-scaled overhead: constant {v['constant overhead']:.1f}% -> "
          f"batch-scaled {v['batch-scaled overhead']:.1f}%; "
          f"spec overhead at g=1 grows {list(g1.values())[0]:.0f}->{list(g1.values())[1]:.0f} ms")
    print("== batch-scaled vs constant on A100 n-gram (held-out split) ==")
    for case, r in res["batch_scaled_a100"].items():
        print(f"{case}: constant {r['constant']:.1f}% -> batch-scaled {r['batch-scaled']:.1f}%")


if __name__ == "__main__":
    main()
