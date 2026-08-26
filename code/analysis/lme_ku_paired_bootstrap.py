#!/usr/bin/env python3
"""
lme_ku_paired_bootstrap.py — 10k paired bootstrap on LongMemEval KU per-question
F1 arrays from May 1 perq rerun.

Data: longmemeval_fact_fsm_perq_results.json  (per_question = [{qid, question_type,
      A_raw, B_fact, C_fact_ts, D_fact_fsm}])

Bootstrap:
    Pairs: B-A, C-A, D-A (+ D-B, D-C for context)
    Metric: paired mean F1 difference
    seed=42, n_boot=10_000, both one- and two-sided p

Output: lme_ku_paired_bootstrap.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
from pathlib import Path
import numpy as np

SRC = Path(f"{_REPO}/results/longmemeval/longmemeval_fact_fsm_perq_results.json")
OUT = Path(f"{_REPO}/results/longmemeval/lme_ku_paired_bootstrap.json")

RNG = np.random.default_rng(42)
N_BOOT = 10_000
ALPHA = 0.05


def bootstrap_mean(xs):
    xs = np.asarray(xs, dtype=np.float64)
    n = len(xs)
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    samples = xs[idx].mean(axis=1)
    lo, hi = np.quantile(samples, [ALPHA / 2, 1 - ALPHA / 2])
    return {"point": float(xs.mean()), "lo": float(lo), "hi": float(hi), "n": n}


def paired_diff(xs, ys):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = len(xs)
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    diffs = ys[idx].mean(axis=1) - xs[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [ALPHA / 2, 1 - ALPHA / 2])
    point = float((ys - xs).mean())
    p_one_sided = float((diffs <= 0).mean()) if point > 0 else float((diffs >= 0).mean())
    p_two_sided = min(1.0, 2 * min(p_one_sided, 1 - p_one_sided))
    return {"point_diff": point, "lo": float(lo), "hi": float(hi), "n": n,
            "p_one_sided": p_one_sided, "p_two_sided": p_two_sided}


def main():
    d = json.load(open(SRC))
    per_q = d.get("per_question", [])
    ku = [p for p in per_q if p["question_type"] == "knowledge-update"]
    print(f"Loaded {len(per_q)} total, {len(ku)} KU", flush=True)

    A = np.array([p["A_raw"] for p in ku])
    B = np.array([p["B_fact"] for p in ku])
    C = np.array([p["C_fact_ts"] for p in ku])
    D = np.array([p["D_fact_fsm"] for p in ku])

    marginal = {
        "A_raw": bootstrap_mean(A),
        "B_fact": bootstrap_mean(B),
        "C_fact_ts": bootstrap_mean(C),
        "D_fact_fsm": bootstrap_mean(D),
    }
    pairs = [("A", "B", A, B), ("A", "C", A, C), ("A", "D", A, D),
             ("B", "D", B, D), ("C", "D", C, D)]
    paired = {}
    for lhs, rhs, xs, ys in pairs:
        paired[f"{rhs}_vs_{lhs}"] = paired_diff(xs, ys)

    out = {
        "source": str(SRC),
        "subset": "knowledge-update",
        "n": len(ku),
        "n_boot": N_BOOT,
        "seed": 42,
        "p_value_type": "both: one-sided = P(Δ_boot <= 0); two-sided = 2 * min(p_1s, 1-p_1s)",
        "marginal_f1": marginal,
        "paired_diff": paired,
    }
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'=' * 78}")
    print(f"  LongMemEval KU paired bootstrap  (n_boot={N_BOOT}, seed=42, n={len(ku)})")
    print(f"{'=' * 78}\n")
    print(f"  Marginal F1:")
    for k, v in marginal.items():
        print(f"    {k:<12} {v['point']*100:5.2f}%  [{v['lo']*100:5.2f}, {v['hi']*100:5.2f}]")
    print(f"\n  Paired Δ F1:")
    for key, v in paired.items():
        sig1 = "***" if v["p_one_sided"] < 0.001 else "** " if v["p_one_sided"] < 0.01 else "*  " if v["p_one_sided"] < 0.05 else "   "
        sig2 = "***" if v["p_two_sided"] < 0.001 else "** " if v["p_two_sided"] < 0.01 else "*  " if v["p_two_sided"] < 0.05 else "   "
        print(f"    {key:<10}  Δ={v['point_diff']*100:+6.2f}pp  "
              f"[{v['lo']*100:+5.2f}, {v['hi']*100:+5.2f}]  "
              f"p_1s={v['p_one_sided']:.4f} {sig1}  p_2s={v['p_two_sided']:.4f} {sig2}")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
