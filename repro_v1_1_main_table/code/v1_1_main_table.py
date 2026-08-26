#!/usr/bin/env python3
"""
v1_1_main_table.py — produce the full ValidMem v1.1 main table:
  Config × {Part A, Part B, Part C, Overall, CRR (Part A clean), EAR (Part B clean)}

CRR = Conflict Resolution Rate (Part A only): ok AND retrieved contains
       NO superseded_decoy.
EAR = Expiry Awareness Rate (Part B only): ok AND retrieved contains
       NO expired_decoy.

Reads:
  validmem_eval_v1_1_per_case.json   (per_case with configs.X.{correct,retrieved} + E_ok)
  validmem_v1.1.json                  (case metadata: superseded/expired/irrelevant decoys)

Saves both a JSON dump and a markdown table.
"""
import json
from pathlib import Path
from collections import defaultdict

_HERE = Path(__file__).resolve().parent.parent  # tar root
V11_PC = _HERE / "inputs" / "validmem_eval_v1_1_per_case.json"
V11_DATA = _HERE / "inputs" / "validmem_v1.1.json"
V11_BOOT = _HERE / "inputs" / "validmem_v1_1_paired_bootstrap.json"
OUT_JSON = _HERE / "outputs" / "validmem_v1_1_main_table.json"
OUT_MD = _HERE / "outputs" / "validmem_v1_1_main_table.md"
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_MD.parent.mkdir(parents=True, exist_ok=True)


def main():
    pc = json.load(open(V11_PC))["per_case"]
    data = json.load(open(V11_DATA))
    case_meta = {c["id"]: c for c in data["cases"]}
    boot = json.load(open(V11_BOOT))

    CONFIGS = ["A", "B", "C", "D", "E"]
    # accuracies
    by_part_correct = defaultdict(lambda: {c: 0 for c in CONFIGS})
    by_part_total = defaultdict(int)
    overall_correct = {c: 0 for c in CONFIGS}
    overall_total = 0
    # CRR (Part_A only): correct AND no SUP decoy in retrieved
    crr_correct = {c: 0 for c in CONFIGS}
    crr_total = 0
    # EAR (Part_B only): correct AND no EXP decoy in retrieved
    ear_correct = {c: 0 for c in CONFIGS}
    ear_total = 0

    for case in pc:
        cid = case["id"]
        part = case["part"]
        meta = case_meta[cid]
        sup_dc = set(meta.get("superseded_decoys", []))
        exp_dc = set(meta.get("expired_decoys", []))

        by_part_total[part] += 1
        overall_total += 1
        if part == "A":
            crr_total += 1
        if part == "B":
            ear_total += 1

        for cfg in CONFIGS:
            if cfg == "E" and "E" not in case.get("configs", {}):
                # Unchanged cases: E_ok stored top-level, retrieved NOT stored
                ok = bool(case.get("E_ok", False))
                retr = set()  # CRR/EAR for E on unchanged cases not measurable here
                # We'll fall back to D's retrieved set for unchanged cases as a proxy
                # (E is supposed to behave like D for CURRENT_STATE queries, which
                # cover all Part_A and Part_B cases by construction). For Part_A/B
                # in our setup, archived_allowed() == False, so E retrieves identically
                # to D.
                if part in ("A", "B"):
                    retr = set(case["configs"]["D"]["retrieved"])
            else:
                cfg_d = case["configs"][cfg]
                ok = bool(cfg_d["correct"])
                retr = set(cfg_d.get("retrieved", []))
            if ok:
                by_part_correct[part][cfg] += 1
                overall_correct[cfg] += 1
            if part == "A" and ok and (retr & sup_dc) == set():
                crr_correct[cfg] += 1
            if part == "B" and ok and (retr & exp_dc) == set():
                ear_correct[cfg] += 1

    def pct(c, n): return round(100.0 * c / n, 2) if n else 0.0

    table = {}
    for cfg in CONFIGS:
        table[cfg] = {
            "Part_A": pct(by_part_correct["A"][cfg], by_part_total["A"]),
            "Part_B": pct(by_part_correct["B"][cfg], by_part_total["B"]),
            "Part_C": pct(by_part_correct["C"][cfg], by_part_total["C"]),
            "Overall": pct(overall_correct[cfg], overall_total),
            "CRR_partA": pct(crr_correct[cfg], crr_total),
            "EAR_partB": pct(ear_correct[cfg], ear_total),
            "_counts": {
                "Part_A_correct": by_part_correct["A"][cfg],
                "Part_A_n": by_part_total["A"],
                "Part_B_correct": by_part_correct["B"][cfg],
                "Part_B_n": by_part_total["B"],
                "Part_C_correct": by_part_correct["C"][cfg],
                "Part_C_n": by_part_total["C"],
                "Overall_correct": overall_correct[cfg],
                "Overall_n": overall_total,
                "CRR_correct": crr_correct[cfg],
                "CRR_n": crr_total,
                "EAR_correct": ear_correct[cfg],
                "EAR_n": ear_total,
            },
        }

    # Bootstrap rows (from v1.1 file already computed)
    paired = boot["paired_diff"]
    def fmt_paired(v):
        sig = ("***" if v["p_two_sided"] < 0.001 else
               "** " if v["p_two_sided"] < 0.01 else
               "*  " if v["p_two_sided"] < 0.05 else "n.s.")
        return f"{v['point_diff']*100:+.2f}pp [{v['lo']*100:+.2f}, {v['hi']*100:+.2f}], p_2s={v['p_two_sided']:.4f} {sig}"

    paired_rows = {
        "D vs A (Overall)":      fmt_paired(paired["Overall__D_vs_A"]),
        "B vs A (Overall)":      fmt_paired(paired["Overall__B_vs_A"]),
        "C vs A (Overall)":      fmt_paired(paired["Overall__C_vs_A"]),
        "D vs B (Overall)":      fmt_paired(paired["Overall__D_vs_B"]),
        "D vs C (Overall)":      fmt_paired(paired["Overall__D_vs_C"]),
        "E vs D (Overall)":      fmt_paired(paired["Overall__E_vs_D"]),
        "ORACLE vs D":           fmt_paired(paired["Overall__ORACLE_vs_D"]),
    }

    # Save JSON
    out = {
        "version": "v1.1",
        "n": overall_total,
        "table": table,
        "paired_diff_summary": paired_rows,
        "part_best": boot["part_best"],
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build markdown
    md = []
    md.append("# ValidMem v1.1 Main Table (strict eval, n=466)\n")
    md.append(f"- **n** = {overall_total} cases (Part_A={by_part_total['A']}, "
              f"Part_B={by_part_total['B']}, Part_C={by_part_total['C']})")
    md.append(f"- **CRR** denominator: Part_A only (n={crr_total})")
    md.append(f"- **EAR** denominator: Part_B only (n={ear_total})")
    md.append(f"- All percentages reported to 2 decimals.")
    md.append("")
    md.append("## Main accuracy table\n")
    md.append("| Config | Part A | Part B | Part C | Overall | CRR | EAR |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for cfg in CONFIGS:
        t = table[cfg]
        md.append(
            f"| {cfg} | {t['Part_A']:.2f}% | {t['Part_B']:.2f}% | "
            f"{t['Part_C']:.2f}% | **{t['Overall']:.2f}%** | "
            f"{t['CRR_partA']:.2f}% | {t['EAR_partB']:.2f}% |"
        )
    md.append("")
    md.append("## Counts (raw correct / n) for verification\n")
    md.append("| Config | Part A | Part B | Part C | Overall | CRR (Part A) | EAR (Part B) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for cfg in CONFIGS:
        c = table[cfg]["_counts"]
        md.append(
            f"| {cfg} | {c['Part_A_correct']}/{c['Part_A_n']} | "
            f"{c['Part_B_correct']}/{c['Part_B_n']} | "
            f"{c['Part_C_correct']}/{c['Part_C_n']} | "
            f"{c['Overall_correct']}/{c['Overall_n']} | "
            f"{c['CRR_correct']}/{c['CRR_n']} | "
            f"{c['EAR_correct']}/{c['EAR_n']} |"
        )
    md.append("")
    md.append("## Paired bootstrap (10k resamples, seed=42, two-sided p)\n")
    md.append("| Comparison | Δ | 95% CI | p_2s |")
    md.append("|---|---:|:---|---:|")
    for label, line in paired_rows.items():
        # Parse the line for table form
        # Format produced: "+10.94pp [+6.65, +15.24], p_2s=0.0000 ***"
        head, p_part = line.rsplit(",", 1)
        delta_str, ci_str = head.split("pp")
        ci_str = ci_str.strip().rstrip("]") + "]"
        p_str = p_part.strip()
        md.append(f"| {label} | {delta_str.strip()}pp | {ci_str} | {p_str} |")
    md.append("")

    md.append("## Part-best (oracle target)\n")
    md.append("| Part | Best config | Accuracy |")
    md.append("|---|---|---:|")
    for part, cfg in boot["part_best"].items():
        a = table[cfg][f"Part_{part}"]
        md.append(f"| Part_{part} | {cfg} | {a:.2f}% |")
    oracle_v = boot["marginal"].get("Overall__ORACLE_best_per_Part", {})
    if oracle_v:
        md.append(f"| **Oracle (Overall)** | best-per-Part | **{oracle_v['point']*100:.2f}%** |")

    OUT_MD.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\nSaved → {OUT_JSON}")
    print(f"Saved → {OUT_MD}")


if __name__ == "__main__":
    main()
