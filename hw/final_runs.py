"""
final_runs.py -- A100 experiments for the final report (run from repo root).

Fixes the weaknesses of the earlier Colab grid:
  * realistic prompts (Alpaca instructions) instead of 6 repetitive synthetic
    prompts; two DISJOINT prompt splits (A, B) so a learned policy can be
    trained on one and scored on the other (held-out evaluation);
  * 2 repeats per (gamma, batch, split) -> mean and std;
  * CUDA graphs ON (no enforce_eager), closer to real serving;
  * per-position acceptance logged from vLLM (accepted_tokens_per_pos);
  * plain-decode calibration in the same (graph) mode as the grid;
  * Poisson serving sweep that stores per-request TPOT so goodput can be
    computed for any SLO afterwards.

Subcommands:
  python hw/final_runs.py grid  --method eagle --gamma 2     (one process per gamma)
  python hw/final_runs.py calib
  python hw/final_runs.py serve --method eagle --gamma 2 --rates 2,4,8,12,16
  python hw/final_runs.py all   --methods eagle,ngram --gammas 0,1,2,3,4
"""
from __future__ import annotations

import argparse, csv, json, os, random, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from psd_hw import (detect_gpu, pick_model, _build_spec_cfg, _sum_metric,  # noqa: E402
                    poisson_arrivals, percentile, _server_up)


def _stream_one(url, model, prompt, max_tokens, rec):
    """Stream one completion; TPOT counts TOKENS (from usage), not SSE chunks.
    With speculative decoding one chunk can carry several tokens, so counting
    chunks overstates per-token latency."""
    import requests
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0.0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    first = None; ntok = 0; chunks = 0
    try:
        resp = requests.post(url + "/v1/completions", data=body, stream=True, timeout=600,
                             headers={"Content-Type": "application/json"})
        for line in resp.iter_lines():
            s = line.decode("utf-8", "ignore") if line else ""
            if not s.startswith("data:"):
                continue
            pay = s[5:].strip()
            if pay == "[DONE]":
                break
            try:
                d = json.loads(pay)
            except Exception:
                continue
            if d.get("usage"):
                ntok = d["usage"].get("completion_tokens", ntok)
            if d.get("choices") and d["choices"][0].get("text"):
                if first is None:
                    first = time.time()
                chunks += 1
                last = time.time()
        # No silent fallback to chunk counting: with speculative decoding a
        # chunk can hold several tokens, which overstates TPOT. A response
        # without a usage record is marked failed and excluded.
        if not ntok:
            rec["ok"] = False; rec["err"] = "no usage record"; rec["chunks"] = chunks
            return
        rec["n_out"] = ntok
        rec["chunks"] = chunks
        rec["tpot"] = ((last - first) / (ntok - 1)) if (first and ntok > 1) else float("nan")
        rec["ok"] = True
    except Exception as e:
        rec["ok"] = False; rec["err"] = str(e)

RES = os.path.join(ROOT, "results_final")
MODEL = "Qwen/Qwen3-8B"
BATCHES = [1, 2, 4, 8, 16, 32, 64]


def prompts_split(split: str, n_total: int = 2000, seed: int = 0):
    """Alpaca instructions; split A = even indices, B = odd (disjoint)."""
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    rows = [r for r in ds.select(range(min(len(ds), 8000)))]
    ps = []
    for r in rows:
        p = r["instruction"] + (("\n\n" + r["input"]) if r.get("input") else "")
        if 20 <= len(p) <= 1500:
            ps.append(p)
    random.Random(seed).shuffle(ps)
    ps = ps[:n_total]
    return ps[0::2] if split == "A" else ps[1::2]


def snapshot(llm):
    try:
        ms = llm.get_metrics()
    except Exception:
        return {}
    out = {"drafts": _sum_metric(ms, "vllm:spec_decode_num_drafts"),
           "draft_tokens": _sum_metric(ms, "vllm:spec_decode_num_draft_tokens"),
           "accepted": _sum_metric(ms, "vllm:spec_decode_num_accepted_tokens"),
           "per_pos": []}
    for m in ms:
        if "per_pos" in getattr(m, "name", "") and getattr(m, "values", None) is not None:
            out["per_pos"] = [float(v) for v in m.values]
    return out


def make_llm(method, gamma, mc):
    from vllm import LLM
    kw = dict(model=mc.target_model, dtype="bfloat16", max_model_len=4096,
              gpu_memory_utilization=0.88, max_num_seqs=64,
              trust_remote_code=True, disable_log_stats=False)
    spec = _build_spec_cfg(method, gamma, mc)
    if spec:
        kw["speculative_config"] = spec
    return LLM(**kw)


def cmd_grid(a):
    os.makedirs(RES, exist_ok=True)
    gpu = detect_gpu()
    mc = pick_model(gpu.total_mem_gb, want_eagle=(a.method == "eagle"), model=MODEL)
    from vllm import SamplingParams
    llm = make_llm(a.method, a.gamma, mc)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens)
    llm.generate(["Hello, warm up."] * 4, SamplingParams(temperature=0.0, max_tokens=16))
    splits = {s: prompts_split(s) for s in ("A", "B")}
    out = os.path.join(RES, f"grid_{a.method}.csv")
    fields = ["method", "gamma", "batch", "split", "rep", "wall_s", "out_tokens",
              "throughput_tok_s", "accept_fraction", "accept_length", "per_pos_rate"]
    new = not os.path.exists(out)
    f = open(out, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
    if new:
        w.writeheader()
    prev = snapshot(llm)
    for B in BATCHES:
        for s in ("A", "B"):
            for rep in range(a.reps):
                rng = random.Random(1000 * B + 10 * rep + (0 if s == "A" else 1))
                ps = rng.sample(splits[s], B)
                t0 = time.time(); outs = llm.generate(ps, sp); dt = time.time() - t0
                ot = sum(len(o.outputs[0].token_ids) for o in outs)
                now = snapshot(llm)
                af = al = 0.0; ppr = ""
                if a.gamma > 0 and now:
                    dd = now["drafts"] - prev["drafts"]
                    dt_ = now["draft_tokens"] - prev["draft_tokens"]
                    da = now["accepted"] - prev["accepted"]
                    af = da / dt_ if dt_ else 0.0
                    al = 1 + (da / dd if dd else 0.0)
                    if now["per_pos"] and dd:
                        pp = [x - (prev["per_pos"][i] if i < len(prev["per_pos"]) else 0)
                              for i, x in enumerate(now["per_pos"])]
                        ppr = ";".join(f"{x / dd:.4f}" for x in pp)
                else:
                    al = 1.0
                prev = now
                row = {"method": a.method, "gamma": a.gamma, "batch": B, "split": s,
                       "rep": rep, "wall_s": round(dt, 4), "out_tokens": ot,
                       "throughput_tok_s": round(ot / dt, 2),
                       "accept_fraction": round(af, 4), "accept_length": round(al, 4),
                       "per_pos_rate": ppr}
                w.writerow(row); f.flush()
                print(row, flush=True)
    f.close()
    return 0


def cmd_calib(a):
    """t_step(B) = (T(n2) - T(n1)) / (n2 - n1), plain decode, graph mode."""
    os.makedirs(RES, exist_ok=True)
    gpu = detect_gpu()
    mc = pick_model(gpu.total_mem_gb, model=MODEL)
    from vllm import SamplingParams
    llm = make_llm("ngram", 0, mc)
    p = "Write a long, detailed essay about the history of computing."
    n1, n2 = 32, 288
    llm.generate([p], SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True))
    rows = []
    for B in BATCHES:
        ts = []
        for n in (n1, n2):
            best = 1e9
            for _ in range(3):
                t0 = time.time()
                llm.generate([p] * B, SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True))
                best = min(best, time.time() - t0)
            ts.append(best)
        step = (ts[1] - ts[0]) / (n2 - n1)
        rows.append({"batch": B, "t_short_s": round(ts[0], 4), "t_long_s": round(ts[1], 4),
                     "step_latency_s": step})
        print(rows[-1], flush=True)
    import numpy as np
    x = np.array([r["batch"] for r in rows], float); y = np.array([r["step_latency_s"] for r in rows])
    k, b = np.polyfit(x, y, 1); r2 = 1 - ((y - (k * x + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    json.dump({"gpu": gpu.name, "model": MODEL, "t_mem_target": b, "t_flop_target": k,
               "fit_r2": r2, "raw": rows}, open(os.path.join(RES, "calibration_a100.json"), "w"), indent=1)
    print(f"t_mem={b*1e3:.2f}ms t_flop={k*1e3:.4f}ms/tok R2={r2:.3f}")
    return 0


def cmd_serve(a):
    os.makedirs(RES, exist_ok=True)
    gpu = detect_gpu()
    mc = pick_model(gpu.total_mem_gb, want_eagle=(a.method == "eagle"), model=MODEL)
    prompts = prompts_split("B")[:a.num_prompts]
    cmd = ["vllm", "serve", mc.target_model, "--dtype", "bfloat16", "--max-model-len", "4096",
           "--gpu-memory-utilization", "0.88", "--max-num-seqs", "64", "--port", str(a.port),
           "--trust-remote-code"]
    if a.gamma > 0:
        cmd += ["--speculative-config", json.dumps(_build_spec_cfg(a.method, a.gamma, mc))]
    log = open(os.path.join(RES, f"serverlog_{a.method}_g{a.gamma}.txt"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    url = f"http://localhost:{a.port}"; t0 = time.time()
    while time.time() - t0 < 1200 and not _server_up(url):
        if proc.poll() is not None:
            print("server died"); return 1
        time.sleep(5)
    out = os.path.join(RES, f"serve_{a.method}.csv")
    new = not os.path.exists(out)
    f = open(out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=["method", "gamma", "rate", "wall_s", "n_ok", "n_fail",
                                      "out_tokens", "tpots", "ntoks", "chunks"])
    if new:
        w.writeheader()
    try:
        # warmup
        run(url, mc.target_model, prompts[:8], [0.0] * 8, a.max_tokens)
        for lam in [float(x) for x in a.rates.split(",")]:
            arr = poisson_arrivals(len(prompts), lam, a.seed)
            recs, wall = run(url, mc.target_model, prompts, arr, a.max_tokens)
            ok = [r for r in recs if r.get("ok")]
            tp = [r["tpot"] for r in ok if r["tpot"] == r["tpot"]]
            if len(ok) < len(recs):
                print(f"WARNING: {len(recs) - len(ok)} requests failed or lacked a usage record", flush=True)
            w.writerow({"method": a.method, "gamma": a.gamma, "rate": lam, "wall_s": round(wall, 3),
                        "n_ok": len(ok), "n_fail": len(recs) - len(ok),
                        "out_tokens": sum(r["n_out"] for r in ok),
                        "tpots": ";".join(f"{r['tpot']:.6f}" for r in ok),
                        "ntoks": ";".join(str(r["n_out"]) for r in ok),
                        "chunks": ";".join(str(r["chunks"]) for r in ok)}); f.flush()
            print(f"g{a.gamma} lam={lam} wall={wall:.1f}s ok={len(ok)} "
                  f"p50={percentile(tp,50)*1e3:.1f}ms p99={percentile(tp,99)*1e3:.1f}ms", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except Exception:
            proc.kill()
        f.close()
    return 0


def run(url, model, prompts, arrivals, max_tokens):
    recs = [dict() for _ in prompts]; ths = []; start = time.time()
    for i, (p, t) in enumerate(zip(prompts, arrivals)):
        d = t - (time.time() - start)
        if d > 0:
            time.sleep(d)
        th = threading.Thread(target=_stream_one, args=(url, model, p, max_tokens, recs[i]))
        th.start(); ths.append(th)
    for th in ths:
        th.join()
    return recs, time.time() - start


def cmd_all(a):
    me = [sys.executable, os.path.abspath(__file__)]
    def go(args):
        print(">>>", " ".join(args), flush=True)
        subprocess.run(me + args, check=False)
    if "calib" in a.stages:
        go(["calib"])
    if "grid" in a.stages:
        for m in a.methods.split(","):
            for g in a.gammas.split(","):
                if m == "ngram" and g == "0":
                    continue  # no-spec is method independent; reuse eagle g0 rows
                go(["grid", "--method", m, "--gamma", g, "--reps", str(a.reps)])
    if "serve" in a.stages:
        for g in a.serve_gammas.split(","):
            go(["serve", "--method", "eagle", "--gamma", g, "--rates", a.rates,
                "--num-prompts", str(a.num_prompts)])
    print("ALL DONE", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["grid", "calib", "serve", "all"])
    ap.add_argument("--method", default="eagle")
    ap.add_argument("--gamma", type=int, default=0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--rates", default="2,4,8,12,16")
    ap.add_argument("--num-prompts", type=int, default=150)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", default="eagle,ngram")
    ap.add_argument("--gammas", default="0,1,2,3,4")
    ap.add_argument("--serve-gammas", default="0,1,2,3")
    ap.add_argument("--stages", default="calib,grid,serve")
    a = ap.parse_args()
    return {"grid": cmd_grid, "calib": cmd_calib, "serve": cmd_serve, "all": cmd_all}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
