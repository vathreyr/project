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
        v.sort()
        res[k] = {"point": point[k], "lo": v[int(0.025 * N_BOOT)], "hi": v[int(0.975 * N_BOOT) - 1]}
    # how often does adding overhead beat the same model without it?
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
    return out


def main():
    tm, tf, _ = af.calib()
    res = {"bootstrap": {}, "extrapolation": {}}
    for m in ("eagle", "ngram"):
        for fit, test in (("A", "B"), ("B", "A")):
            res["bootstrap"][f"{m} {fit}->{test}"] = bootstrap(m, fit, test, tm, tf)
        res["extrapolation"][m] = extrapolate(m, tm, tf)
    res["v100_lobo"] = v100_lobo()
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


if __name__ == "__main__":
    main()
