#!/usr/bin/env python3
"""cross_llm_ci.py — paired bootstrap CI for each LLM's D-A on ValidMem v1.1.

For each spot_check_validmem_{model}_full_v1_1.json (per-case A/D booleans):
  Δ = D - A (paired, n=466)
  95% CI + two-sided p from 10k bootstrap (seed=42).

Output: cross_llm_ci.json + markdown table.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
from pathlib import Path
from glob import glob
import numpy as np

SC_DIR = Path(f"{_REPO}/results/spot_check")
OUT_JSON = SC_DIR / "cross_llm_ci.json"
OUT_MD = Path(f"{_REPO}/results/paper/cross_llm_ci_table.md")

RNG = np.random.default_rng(42)
N_BOOT = 10_000


def paired_diff(xs, ys):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = len(xs)
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    diffs = ys[idx].mean(axis=1) - xs[idx].mean(axis=1)
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    point = float((ys - xs).mean())
    if point > 0:
        p1 = float((diffs <= 0).mean())
    elif point < 0:
        p1 = float((diffs >= 0).mean())
    else:
        p1 = 0.5
    p2 = min(1.0, 2 * min(p1, 1 - p1))
    return {"delta_pp": point * 100,
            "ci_lo_pp": float(lo) * 100,
            "ci_hi_pp": float(hi) * 100,
            "p_one_sided": p1,
            "p_two_sided": p2,
            "n": n}


def main():
    results = {}
    for f in sorted(glob(str(SC_DIR / "spot_check_validmem_*_full_v1_1.json"))):
        if "checkpoint" in f:
            continue
        d = json.load(open(f))
        model = d.get("model") or Path(f).stem.replace("spot_check_validmem_", "").replace("_full_v1_1", "")
        pc = d["per_case"]
        A = [p.get("A_correct", p.get(f"A_{model}_correct", 0)) for p in pc]
        Dc = [p.get("D_correct", p.get(f"D_{model}_correct", 0)) for p in pc]
        # Handle early-schema from claude run where keys were A_claude_correct / D_claude_correct
        if sum(Dc) == 0 and sum(A) == 0:
            A = [p.get(f"A_{model}_correct", 0) for p in pc]
            Dc = [p.get(f"D_{model}_correct", 0) for p in pc]
        diff_llm = paired_diff(A, Dc)

        # Old endpoint control: same retrieval evaluated by old LLM
        A_old = [p.get("A_old_correct", 0) for p in pc]
        D_old = [p.get("D_old_correct", 0) for p in pc]
        diff_old = paired_diff(A_old, D_old)

        results[model] = {
            "n": len(pc),
            "mean_A_pct": float(np.mean(A) * 100),
            "mean_D_pct": float(np.mean(Dc) * 100),
            "paired_DA_LLM": diff_llm,
            "paired_DA_old_control": diff_old,
        }

    # Reference: old (gpt-4o-mini) from validmem_v1_1_paired_bootstrap.json
    v11 = json.load(open(f"{_REPO}/results/validmem/validmem_v1_1_paired_bootstrap.json"))
    old_da = v11["paired_diff"]["Overall__D_vs_A"]
    results["old"] = {
        "n": 466,
        "mean_A_pct": v11["marginal"]["Overall__A"]["point"] * 100,
        "mean_D_pct": v11["marginal"]["Overall__D"]["point"] * 100,
        "paired_DA_LLM": {
            "delta_pp": old_da["point_diff"] * 100,
            "ci_lo_pp": old_da["lo"] * 100,
            "ci_hi_pp": old_da["hi"] * 100,
            "p_one_sided": old_da["p_one_sided"],
            "p_two_sided": old_da["p_two_sided"],
            "n": old_da["n"],
        },
        "paired_DA_old_control": None,
    }

    json.dump(results, open(OUT_JSON, "w"), indent=2, ensure_ascii=False)
    print(f"Saved → {OUT_JSON}", flush=True)

    # Markdown table
    order = ["old", "claude", "gpt5", "gpt4o", "qwen3", "qwen25", "deepseek", "gemini", "glm5"]
    lines = ["# Cross-LLM Paired Δ on ValidMem v1.1 (n=466)\n",
             "_Paired bootstrap, 10k samples, seed=42, two-sided p._\n",
             "| LLM | Family | A% | D% | Δ (D−A) | 95% CI | p_2s | sig |",
             "|---|---|---:|---:|---:|---|---:|:---:|"]
    for m in order:
        if m not in results:
            continue
        r = results[m]
        d = r["paired_DA_LLM"]
        fam = {"old": "ref (Old endpoint)",
               "claude": "Anthropic", "gpt5": "OpenAI", "gpt4o": "OpenAI",
               "qwen3": "Alibaba (thinking)", "qwen25": "Alibaba (weak)",
               "deepseek": "DeepSeek", "gemini": "Google (thinking)",
               "glm5": "Zhipu (thinking)"}[m]
        p = d["p_two_sided"]
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        lines.append(f"| {m} | {fam} | {r['mean_A_pct']:.2f}% | {r['mean_D_pct']:.2f}% | "
                     f"**+{d['delta_pp']:.2f}pp** | [{d['ci_lo_pp']:+.2f}, {d['ci_hi_pp']:+.2f}] | "
                     f"{p:.4f} | {sig} |")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved → {OUT_MD}\n", flush=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
