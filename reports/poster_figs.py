"""Poster-scale figures (large type) from results_final/summary.json and the serving summary."""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results_final")
OUT = os.path.join(ROOT, "reports", "poster_assets")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18,
                     "legend.fontsize": 15, "xtick.labelsize": 15, "ytick.labelsize": 15,
                     "axes.spines.top": False, "axes.spines.right": False})
NICE = {"eagle": "EAGLE-3", "ngram": "n-gram"}
GCOL = {0: "#555555", 1: "#e08a1e", 2: "#2a9d58", 3: "#c7382f", 4: "#7b4fb5"}
s = json.load(open(os.path.join(RES, "summary.json")))


def xt(ax):
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64]); ax.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])


# 1. speedup vs batch
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for ax, ev in zip(axes, s["evals"]):
    xs = ev["batches"]
    for g in ev["gammas"]:
        if g == 0:
            continue
        ys = [ev["thr_all"][f"{g},{b}"][0] / ev["thr_all"][f"0,{b}"][0] for b in xs]
        ax.plot(xs, ys, marker="o", ms=7, lw=3, color=GCOL[g], label=f"γ={g}")
    ax.axhline(1, color="k", lw=1.5, ls="--")
    xt(ax); ax.set_xlabel("batch size"); ax.set_title(NICE[ev["method"]]); ax.grid(alpha=.3)
axes[0].set_ylabel("throughput ÷ no-spec"); axes[0].legend(ncol=2, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "poster_speedup.png"), dpi=250); plt.close(fig)

# 2. ablation, grouped by drafter, both directions
evs = sorted(s["evals"] + s["evals_swapped"], key=lambda e: (e["method"] != "eagle", e["fit"]))
names = [("cm-corrected", "roofline (corrected α)", "#b9bfca"),
         ("abl: positional, no overhead", "roofline (positional acceptance)", "#8a93a5"),
         ("abl: corrected + overhead", "+ inferred overhead (corrected α)", "#2f6fdd"),
         ("cm-positional", "+ inferred overhead (positional)", "#163f8c")]
fig, ax = plt.subplots(figsize=(13, 6.2))
w = 0.8 / len(names)
for j, (k, lab, c) in enumerate(names):
    vals = [e["policies"][k]["worst"] for e in evs]
    bars = ax.bar(np.arange(len(evs)) + j * w, vals, w, color=c, label=lab)
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", fontsize=14)
for i, e in enumerate(evs):
    bf = min(e["policies"][k]["worst"] for k in e["policies"] if k.startswith("static") or k == "no-spec")
    ax.hlines(bf, i - 0.08, i + 0.72, colors="k", linestyles=":", lw=2.2)
ax.plot([], [], "k:", lw=2.2, label="best fixed γ (incl. no-spec)")
ax.set_xticks(np.arange(len(evs)) + w * 1.5)
ax.set_xticklabels([f"{NICE[e['method']]}\nfit {e['fit']} → test {e['test']}" for e in evs])
ax.set_ylabel("held-out worst-case shortfall (%)")
ax.set_ylim(0, 21); ax.legend(ncol=2, loc="upper left", frameon=False); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "poster_ablation.png"), dpi=250); plt.close(fig)

# 3. serving
rows = list(csv.DictReader(open(os.path.join(RES, "serve_eagle_summary.csv"))))
for r in rows:
    for k in r:
        r[k] = float(r[k])
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for g in (0, 1, 2, 3):
    rr = [r for r in rows if r["gamma"] == g]
    x = [r["rate"] for r in rr]
    lab = "no-spec" if g == 0 else f"γ={g}"
    axes[0].plot(x, [r["p50_ms"] for r in rr], marker="o", ms=7, lw=3, color=GCOL[g], label=lab)
    axes[0].fill_between(x, [r["p50_ms"] for r in rr], [r["p99_ms"] for r in rr], color=GCOL[g], alpha=.12)
    for ax, slo in zip(axes[1:], (12, 16)):
        ax.plot(x, [r[f"good{slo}"] for r in rr], marker="o", ms=7, lw=3, color=GCOL[g], label=lab)
axes[0].set_title("TPOT (p50 line, p99 band)"); axes[0].set_ylabel("ms"); axes[0].legend()
for ax, slo in zip(axes[1:], (12, 16)):
    ax.plot([2, 16], [2, 16], "k:", lw=1.5); ax.set_title(f"goodput, TPOT SLO {slo} ms"); ax.set_ylabel("req/s")
for ax in axes:
    ax.set_xlabel("arrival rate (req/s)"); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "poster_serving.png"), dpi=250); plt.close(fig)
print("ok", os.listdir(OUT))
