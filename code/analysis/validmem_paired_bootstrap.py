#!/usr/bin/env python3
"""
v1_1_paired_bootstrap.py — 10k paired bootstrap on cleaned v1.1 per_case.

Computes:
    - Marginal CIs for A/B/C/D/E × Overall/Part_A/Part_B/Part_C
    - Paired Δ for B-A, C-A, D-A, D-B, D-C, E-A, E-D, E-C (Part_C only)
    - Oracle best-per-Part vs D
    - Comparison vs v1 numbers (470) to show headline drift
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, math
from pathlib import Path
from collections import defaultdict
import numpy as np

V11 = Path(f"{_REPO}/results/validmem/validmem_eval_v1_1_per_case.json")
V1 = Path(f"{_REPO}/results/validmem/validmem_paired_user_spec.json")
OUT = Path(f"{_REPO}/results/validmem/validmem_v1_1_paired_bootstrap.json")

RNG = np.random.default_rng(42)
N_BOOT = 10_000
ALPHA = 0.05
CONFIGS = ["A", "B", "C", "D", "E"]


def bootstrap_mean(xs):
    xs = np.asarray(xs, dtype=np.float64)
    n = len(xs)
    if n == 0:
        return {"point": 0.0, "lo": 0.0, "hi": 0.0, "n": 0}
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    samples = xs[idx].mean(axis=1)
    lo, hi = np.quantile(samples, [ALPHA / 2, 1 - ALPHA / 2])
    return {"point": float(xs.mean()), "lo": float(lo), "hi": float(hi), "n": n}


def paired_diff(xs, ys):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = len(xs)
    if n == 0:
        return {"point_diff": 0.0, "lo": 0.0, "hi": 0.0, "n": 0,
                "p_one_sided": 1.0, "p_two_sided": 1.0}
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    diffs = ys[idx].mean(axis=1) - xs[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [ALPHA / 2, 1 - ALPHA / 2])
    point = float((ys - xs).mean())
    if point > 0:
        p_one = float((diffs <= 0).mean())
    elif point < 0:
        p_one = float((diffs >= 0).mean())
    else:
        p_one = 0.5
    p_two = min(1.0, 2 * min(p_one, 1 - p_one))
    return {"point_diff": point, "lo": float(lo), "hi": float(hi),
            "n": n, "p_one_sided": p_one, "p_two_sided": p_two}


def main():
    d = json.load(open(V11))
    pc = d["per_case"]
    print(f"Loaded {len(pc)} cleaned cases", flush=True)

    # Build buckets: bucket → config → list[0/1]
    buckets = defaultdict(lambda: defaultdict(list))
    for c in pc:
        for cfg in CONFIGS:
            v = int(bool(c["configs"][cfg]["correct"])) if cfg in c.get("configs", {}) else int(bool(c.get("E_ok", False)))
            # E_ok stored at top level for unchanged cases
            if cfg == "E" and "E" not in c.get("configs", {}):
                v = int(bool(c.get("E_ok", False)))
            buckets["Overall"][cfg].append(v)
            buckets[f"Part_{c['part']}"][cfg].append(v)

    marginal = {}
    paired = {}
    for bucket, cfgs in buckets.items():
        for cfg in CONFIGS:
            marginal[f"{bucket}__{cfg}"] = bootstrap_mean(cfgs[cfg])

    pairs = [("A", "B"), ("A", "C"), ("A", "D"), ("B", "D"), ("C", "D"),
             ("A", "E"), ("D", "E"), ("C", "E")]
    for bucket, cfgs in buckets.items():
        for a, b in pairs:
            paired[f"{bucket}__{b}_vs_{a}"] = paired_diff(cfgs[a], cfgs[b])

    # Oracle best-per-Part
    part_best = {}
    for part in ["A", "B", "C"]:
        mp = buckets[f"Part_{part}"]
        best = max(CONFIGS, key=lambda c: np.mean(mp[c]))
        part_best[part] = best
    oracle_xs = []
    for c in pc:
        bestcfg = part_best[c["part"]]
        v = int(bool(c["configs"].get(bestcfg, {}).get("correct", c.get("E_ok", False)))) \
            if bestcfg != "E" else int(bool(c.get("E_ok", False)))
        oracle_xs.append(v)
    marginal["Overall__ORACLE_best_per_Part"] = bootstrap_mean(oracle_xs)
    paired["Overall__ORACLE_vs_D"] = paired_diff(buckets["Overall"]["D"], oracle_xs)
    paired["Overall__ORACLE_vs_E"] = paired_diff(buckets["Overall"]["E"], oracle_xs)

    out = {
        "version": "v1.1",
        "n": len(pc),
        "n_boot": N_BOOT,
        "seed": 42,
        "alpha": ALPHA,
        "part_best": part_best,
        "marginal": marginal,
        "paired_diff": paired,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── Compare vs v1 ─────────────────────────────────────────────────
    v1 = json.load(open(V1))

    def fmt(v):
        return f"{v['point_diff']*100:+5.2f}pp [{v['lo']*100:+5.2f}, {v['hi']*100:+5.2f}]  p_2s={v['p_two_sided']:.4f}"

    print(f"\n{'='*88}")
    print(f"  v1.1 paired bootstrap (n={len(pc)}, n_boot={N_BOOT}, seed=42)")
    print(f"{'='*88}\n")

    print(f"  Marginal accuracy (Overall):")
    for cfg in CONFIGS:
        v = marginal[f"Overall__{cfg}"]
        print(f"    {cfg}  {v['point']*100:5.2f}%  [{v['lo']*100:5.2f}, {v['hi']*100:5.2f}]  n={v['n']}")
    o = marginal["Overall__ORACLE_best_per_Part"]
    print(f"    ORACLE  {o['point']*100:5.2f}%  [{o['lo']*100:5.2f}, {o['hi']*100:5.2f}]")

    print(f"\n  Paired Δ (Overall, two-sided p):")
    for key, v in paired.items():
        if not key.startswith("Overall__"):
            continue
        sig = "***" if v["p_two_sided"] < 0.001 else "** " if v["p_two_sided"] < 0.01 else "*  " if v["p_two_sided"] < 0.05 else "   "
        print(f"    {key.replace('Overall__',''):<22} {fmt(v)} {sig}")

    print(f"\n  Per-Part D vs A:")
    for bucket in ["Part_A", "Part_B", "Part_C"]:
        v = paired[f"{bucket}__D_vs_A"]
        sig = "***" if v["p_two_sided"] < 0.001 else "** " if v["p_two_sided"] < 0.01 else "*  " if v["p_two_sided"] < 0.05 else "   "
        n = marginal[f"{bucket}__A"]["n"]
        print(f"    {bucket} (n={n}): {fmt(v)} {sig}")

    # Headline diff vs v1
    print(f"\n{'='*88}")
    print(f"  HEADLINE DIFF v1 → v1.1")
    print(f"{'='*88}")
    v1_da = v1["paired_diff"].get("D-A", {})
    v11_da = paired["Overall__D_vs_A"]
    if v1_da:
        print(f"  v1   (n=470): D-A Δ={v1_da['delta_pp']:+.2f}pp [{v1_da['ci_lo_pp']:+.2f}, {v1_da['ci_hi_pp']:+.2f}], p_1s={v1_da['p_one_sided']:.4f}")
    print(f"  v1.1 (n={len(pc)}): D-A Δ={v11_da['point_diff']*100:+.2f}pp [{v11_da['lo']*100:+.2f}, {v11_da['hi']*100:+.2f}], p_2s={v11_da['p_two_sided']:.4f}")

    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
