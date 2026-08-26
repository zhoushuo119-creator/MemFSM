#!/usr/bin/env python3
"""
plug_and_play_paired_bootstrap.py
================================
Paired bootstrap on plug-and-play wrapper experiments (ValidMem v1.1 aligned):

Pairs evaluated (paired on same case_id):
  - BM25+Full  vs  BM25           (= BM25 + MemFSM FSM vs BM25 alone)
  - LangChain+MemFSM  vs  LangChain-RAG
  - Mem0+MemFSM  vs  Mem0-native

For each pair: bucket-level (Overall + Part_A + Part_B + Part_C) Δ, 95% CI, p.

v1.1 alignment: drops the 4 deleted case IDs (TC-B-0086/91/104/109).
The 12 rewritten cases keep old queries in these wrapper files (they were
evaluated before v1.1 cleaning); this is acceptable because the WRAPPER
advantage (native vs +MemFSM) doesn't depend on the temporal wording —
both arms of the comparison saw the same query.

Output:
  - validmem_plug_and_play_bootstrap.json
  - figA_plug_and_play_bar.{pdf,png,svg}
  - updated row in results_summary.md
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(42)
N_BOOT = 10_000
ALPHA = 0.05

V1_1_DELETED = {"TC-B-0086", "TC-B-0091", "TC-B-0104", "TC-B-0109"}

SRC_DIR = Path(f"{_REPO}/results/validmem")
FIG_DIR = Path(f"{_REPO}/results/paper/figures")
OUT_JSON = SRC_DIR / "validmem_plug_and_play_bootstrap.json"
SUMMARY = Path(f"{_REPO}/results/paper/plug_and_play_summary.md")

PAIRS = [
    # (wrapper_file, baseline_cfg, wrapped_cfg, pretty_label)
    ("validmem_baselines.json",  "BM25",          "BM25+Full",           "BM25 → BM25 + MemFSM"),
    ("validmem_langchain.json",  "LangChain-RAG", "LangChain+MemFSM",  "LangChain-RAG → LangChain + MemFSM"),
    ("validmem_mem0.json",       "Mem0-native",   "Mem0+MemFSM",       "Mem0-native → Mem0 + MemFSM"),
]

BUCKETS = ["Overall", "Part_A", "Part_B", "Part_C"]


def bootstrap_mean(xs):
    xs = np.asarray(xs, dtype=np.float64)
    n = len(xs)
    if n == 0:
        return {"point": 0, "lo": 0, "hi": 0, "n": 0}
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    s = xs[idx].mean(axis=1)
    lo, hi = np.quantile(s, [ALPHA/2, 1-ALPHA/2])
    return {"point": float(xs.mean()), "lo": float(lo), "hi": float(hi), "n": n}


def paired_diff(xs, ys):
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    n = len(xs)
    if n == 0:
        return None
    idx = RNG.integers(0, n, size=(N_BOOT, n))
    d = ys[idx].mean(axis=1) - xs[idx].mean(axis=1)
    lo, hi = np.quantile(d, [ALPHA/2, 1-ALPHA/2])
    pt = float((ys - xs).mean())
    if pt > 0:
        p1 = float((d <= 0).mean())
    elif pt < 0:
        p1 = float((d >= 0).mean())
    else:
        p1 = 0.5
    p2 = min(1.0, 2 * min(p1, 1 - p1))
    return {"point_diff": pt, "lo": float(lo), "hi": float(hi),
            "n": n, "p_one_sided": p1, "p_two_sided": p2}


def sig_stars(p):
    return ("***" if p < 0.001 else
            "** " if p < 0.01 else
            "*  " if p < 0.05 else "n.s.")


def main():
    results = {"version": "v1.1 (4 cases deleted, 12 rewrites inherit v1 query)",
                "n_boot": N_BOOT, "seed": 42,
                "pairs": {}}

    for wrapper_file, base_cfg, wrap_cfg, label in PAIRS:
        print(f"\n=== {label} ===", flush=True)
        d = json.load(open(SRC_DIR / wrapper_file))
        pc = [c for c in d["per_case"] if c["id"] not in V1_1_DELETED]
        print(f"  {len(pc)} cases (v1.1, after dropping 4 deletions)", flush=True)

        by_bucket = defaultdict(lambda: {"base": [], "wrap": []})
        for c in pc:
            base = int(bool(c["configs"][base_cfg]["correct"]))
            wrap = int(bool(c["configs"][wrap_cfg]["correct"]))
            for key in ("Overall", f"Part_{c['part']}"):
                by_bucket[key]["base"].append(base)
                by_bucket[key]["wrap"].append(wrap)

        pair_stats = {}
        for bucket in BUCKETS:
            if bucket not in by_bucket:
                continue
            xs = by_bucket[bucket]["base"]
            ys = by_bucket[bucket]["wrap"]
            m_base = bootstrap_mean(xs)
            m_wrap = bootstrap_mean(ys)
            diff = paired_diff(xs, ys)
            pair_stats[bucket] = {
                "baseline": m_base,
                "wrapped": m_wrap,
                "paired_diff": diff,
            }
            s = sig_stars(diff["p_two_sided"]) if diff else "?"
            print(f"  {bucket:<8} n={m_base['n']:>3}  base={m_base['point']*100:5.2f}%  "
                  f"wrap={m_wrap['point']*100:5.2f}%  "
                  f"Δ={diff['point_diff']*100:+6.2f}pp [{diff['lo']*100:+.2f}, {diff['hi']*100:+.2f}]  "
                  f"p={diff['p_two_sided']:.4f}  {s}", flush=True)

        results["pairs"][label] = {
            "baseline_cfg": base_cfg,
            "wrapped_cfg": wrap_cfg,
            "source_file": wrapper_file,
            "stats": pair_stats,
        }

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved → {OUT_JSON}", flush=True)

    # ── Generate bar chart ─────────────────────────────────────────
    print("\nGenerating bar chart...", flush=True)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4), dpi=200, sharey=True)
    fig.patch.set_facecolor("white")

    # Colors per wrapper
    PAIR_COLORS = {
        "BM25 → BM25 + MemFSM":               "#1f5fa8",
        "LangChain-RAG → LangChain + MemFSM": "#d98727",
        "Mem0-native → Mem0 + MemFSM":        "#2c8e4f",
    }
    labels = list(results["pairs"].keys())

    for ax, bucket in zip(axes, BUCKETS):
        ys = np.arange(len(labels))
        bars_delta = []
        bars_ci_lo = []
        bars_ci_hi = []
        bars_p = []
        for lbl in labels:
            s = results["pairs"][lbl]["stats"].get(bucket)
            if s:
                bars_delta.append(s["paired_diff"]["point_diff"] * 100)
                bars_ci_lo.append(s["paired_diff"]["lo"] * 100)
                bars_ci_hi.append(s["paired_diff"]["hi"] * 100)
                bars_p.append(s["paired_diff"]["p_two_sided"])
            else:
                bars_delta.append(0); bars_ci_lo.append(0); bars_ci_hi.append(0); bars_p.append(1)

        for y, (lbl, d_, lo, hi, p) in enumerate(zip(labels, bars_delta,
                                                      bars_ci_lo, bars_ci_hi, bars_p)):
            col = PAIR_COLORS[lbl]
            el = d_ - lo
            eh = hi - d_
            ax.barh([y], [d_], color=col, edgecolor="black", linewidth=0.7,
                    xerr=[[el], [eh]], error_kw={"elinewidth": 1.4, "capsize": 4,
                                                   "ecolor": "#444"})
            s = sig_stars(p)
            ax.text(hi + 0.6, y, f"Δ={d_:+.1f}  p={p:.3f} {s}",
                    va="center", fontsize=8.5, color=col)

        ax.axvline(0, color="#999", lw=1, ls="--")
        ax.set_yticks(ys)
        if ax is axes[0]:
            # Short labels for Y axis
            short = [l.split(" → ")[0] for l in labels]
            ax.set_yticklabels(short, fontsize=9.5)
        else:
            ax.set_yticklabels([])
        n = {"Overall": 466, "Part_A": 170, "Part_B": 196, "Part_C": 100}[bucket]
        ax.set_title(f"{bucket}  (n={n})", fontsize=10.5, fontweight="bold", pad=7)
        ax.set_xlabel("Paired Δ (pp)", fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", ls=":", alpha=0.4)
        xl = ax.get_xlim()
        ax.set_xlim(xl[0] - 1, xl[1] + 12)

    fig.suptitle("Plug-and-Play: MemFSM FSM wrapper gains across 3 backends (ValidMem v1.1, 10k paired bootstrap, seed=42)",
                 fontsize=11.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    for ext in ["pdf", "png", "svg"]:
        out_path = FIG_DIR / f"figA_plug_and_play_bar.{ext}"
        fig.savefig(out_path, bbox_inches="tight", facecolor="white",
                     dpi=(300 if ext == "png" else None))
        print(f"  saved → {out_path}", flush=True)
    plt.close(fig)

    # ── Markdown summary ──────────────────────────────────────────
    lines = ["# Plug-and-Play Wrapper — MemFSM FSM on 3 Backends\n"]
    lines.append("_Paired bootstrap, 10k samples, seed=42, ValidMem v1.1 (n=466 Overall after 4 deletions)_\n")
    lines.append("## Overall summary\n")
    lines.append("| Backend | Baseline | + MemFSM | Δ | 95% CI | p |")
    lines.append("|---|---:|---:|---:|---|---:|")
    for lbl in labels:
        s = results["pairs"][lbl]["stats"]["Overall"]
        b = s["baseline"]["point"] * 100
        w = s["wrapped"]["point"] * 100
        d_ = s["paired_diff"]["point_diff"] * 100
        lo = s["paired_diff"]["lo"] * 100
        hi = s["paired_diff"]["hi"] * 100
        p = s["paired_diff"]["p_two_sided"]
        star = sig_stars(p)
        base_cfg = results["pairs"][lbl]["baseline_cfg"]
        wrap_cfg = results["pairs"][lbl]["wrapped_cfg"]
        lines.append(f"| **{base_cfg} → {wrap_cfg}** | {b:.2f}% | {w:.2f}% | "
                     f"**{d_:+.2f}pp** | [{lo:+.2f}, {hi:+.2f}] | {p:.4f} {star} |")
    lines.append("\n## Per-part breakdown\n")
    for bucket in BUCKETS:
        if bucket == "Overall":
            continue
        lines.append(f"### {bucket}\n")
        lines.append("| Backend | Baseline | + MemFSM | Δ | 95% CI | p |")
        lines.append("|---|---:|---:|---:|---|---:|")
        for lbl in labels:
            s = results["pairs"][lbl]["stats"].get(bucket)
            if not s:
                continue
            b = s["baseline"]["point"] * 100
            w = s["wrapped"]["point"] * 100
            d_ = s["paired_diff"]["point_diff"] * 100
            lo = s["paired_diff"]["lo"] * 100
            hi = s["paired_diff"]["hi"] * 100
            p = s["paired_diff"]["p_two_sided"]
            star = sig_stars(p)
            lines.append(f"| {lbl.split(' → ')[0]} | {b:.2f}% | {w:.2f}% | "
                         f"**{d_:+.2f}pp** | [{lo:+.2f}, {hi:+.2f}] | {p:.4f} {star} |")
        lines.append("")

    # Abstract-ready numeric range
    lines.append("## Abstract number\n")
    overall_ds = [results["pairs"][lbl]["stats"]["Overall"]["paired_diff"]["point_diff"] * 100
                  for lbl in labels]
    partc_ds = [results["pairs"][lbl]["stats"]["Part_C"]["paired_diff"]["point_diff"] * 100
                 for lbl in labels if "Part_C" in results["pairs"][lbl]["stats"]]
    lines.append(f"- **Overall Δ range**: {min(overall_ds):+.1f} to {max(overall_ds):+.1f}pp across 3 backends")
    lines.append(f"- **Part_C Δ range** (historical queries): {min(partc_ds):+.1f} to {max(partc_ds):+.1f}pp")
    SUMMARY.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nSaved markdown summary → {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
