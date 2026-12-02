"""
aggregate_serving.py -- raw serving CSV -> summary consumed by analysis_final.py

  python hw/aggregate_serving.py results_final/serve_eagle.csv \
         results_final/serve_eagle_summary.csv

Input (written by hw/final_runs.py serve): one row per (gamma, rate) with
per-request TPOTs (seconds, token-counted), token counts and chunk counts.
Output: TPOT mean/p50/p90/p99 in ms and goodput (req/s) at TPOT SLOs of
10-18 ms, where goodput = requests meeting the SLO / wall-clock seconds.
"""
import csv
import sys

import numpy as np

SLOS_MS = [10, 11, 12, 13, 14, 15, 16, 18]


def main(src, dst):
    rows = list(csv.DictReader(open(src)))
    out = open(dst, "w", newline="")
    w = csv.writer(out)
    w.writerow(["gamma", "rate", "wall_s", "n_ok", "out_tokens", "mean_tpot_ms", "p50_ms",
                "p90_ms", "p99_ms"] + [f"good{s}" for s in SLOS_MS])
    for r in rows:
        t = np.array([float(x) for x in r["tpots"].split(";") if x]) * 1e3
        t = t[~np.isnan(t)]
        wall = float(r["wall_s"])
        if r.get("n_fail") not in (None, "", "0"):
            print(f"note: gamma={r['gamma']} rate={r['rate']} had {r['n_fail']} failed requests",
                  file=sys.stderr)
        w.writerow([r["gamma"], r["rate"], r["wall_s"], r["n_ok"], r["out_tokens"],
                    f"{t.mean():.2f}", f"{np.percentile(t, 50):.2f}", f"{np.percentile(t, 90):.2f}",
                    f"{np.percentile(t, 99):.2f}"] + [f"{(t <= s).sum() / wall:.3f}" for s in SLOS_MS])
        if r.get("chunks"):
            ch = np.array([int(x) for x in r["chunks"].split(";") if x])
            nt = np.array([int(x) for x in r["ntoks"].split(";") if x])
            print(f"gamma={r['gamma']} rate={r['rate']}: tokens per stream chunk = "
                  f"{nt.sum() / ch.sum():.2f}", file=sys.stderr)
    out.close()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
