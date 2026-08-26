#!/usr/bin/env python3
"""
Open-source judge replication: use Qwen3 (100B+) as judge
to re-evaluate the main table (A/B/C/D), proving results hold
without GPT-family judges.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import sys
import time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, f"{_REPO}/code/spot_check")
from llm_adapter import call

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem.json")
PC_FILE = Path(f"{_REPO}/results/validmem/validmem_eval_v1_1_per_case.json")
S1_FILE = Path(f"{_REPO}/results/validmem/s1_multisource_answers.json")
OUT_FILE = Path(f"{_REPO}/results/validmem/judge_qwen3_replication.json")

JUDGE_MODEL = "qwen3"

JUDGE_PROMPT = """Grade this memory-QA prediction.
Question: {query}
Expected answer: {expected}
Wrong answers: {wrong}
Prediction: {prediction}
Does the prediction convey the correct answer? Accept paraphrases/synonyms.
If expected is "expired" and prediction says info is outdated/ended/no longer valid, that's correct.
Reply one word: YES or NO"""


def main():
    data = json.load(open(DATA_FILE))
    pc_data = json.load(open(PC_FILE))
    s1_data = json.load(open(S1_FILE))

    case_meta = {c["id"]: c for c in data["cases"]}
    pc_by_id = {c["id"]: c for c in pc_data["per_case"]}
    s1_by_id = {r["id"]: r for r in s1_data["results"]}

    configs = ["A", "B", "C", "D"]
    results = {cfg: [] for cfg in configs}

    print(f"Open-source judge replication: {JUDGE_MODEL}, {len(data['cases'])} cases", flush=True)

    for ci, case in enumerate(data["cases"]):
        cid = case["id"]
        meta = case_meta[cid]
        pc = pc_by_id[cid]
        s1 = s1_by_id.get(cid, {})
        expected = s1.get("consensus") or meta["expected_answer"]
        wrong = meta.get("wrong_answers", [])
        query = meta["query"]

        for cfg in configs:
            c = pc["configs"][cfg]
            answer = c.get("answer", "")
            if not answer:
                results[cfg].append({"id": cid, "correct": 0})
                continue

            prompt = JUDGE_PROMPT.format(query=query, expected=expected,
                                        wrong=str(wrong), prediction=answer[:300])
            for attempt in range(3):
                ans = call(JUDGE_MODEL, [{"role": "user", "content": prompt}],
                           max_tokens=5, temperature=0.0)
                if ans:
                    ok = "YES" in ans.upper()
                    results[cfg].append({"id": cid, "correct": int(ok)})
                    break
                time.sleep(2)
            else:
                results[cfg].append({"id": cid, "correct": 0})
            time.sleep(0.1)

        if (ci + 1) % 50 == 0:
            n = ci + 1
            line = f"  [{n}/466]"
            for cfg in configs:
                correct = sum(r["correct"] for r in results[cfg][:n])
                line += f" {cfg}={100*correct/n:.1f}%"
            print(line, flush=True)

    # Summary
    print(f"\n{'='*60}")
    print(f"  Open-source Judge ({JUDGE_MODEL}) Replication")
    print(f"{'='*60}")

    table = {}
    for cfg in configs:
        by_part = defaultdict(lambda: {"correct": 0, "n": 0})
        for r, case in zip(results[cfg], data["cases"]):
            by_part[case["part"]]["correct"] += r["correct"]
            by_part[case["part"]]["n"] += 1
            by_part["ALL"]["correct"] += r["correct"]
            by_part["ALL"]["n"] += 1

        row = {}
        for part in ["A", "B", "C", "ALL"]:
            n = by_part[part]["n"]
            c = by_part[part]["correct"]
            row[f"Part_{part}"] = round(100 * c / n, 2) if n else 0
        table[cfg] = row

    print(f"{'Config':<8} {'Part A':>8} {'Part B':>8} {'Part C':>8} {'Overall':>9}")
    print("-" * 42)
    for cfg in configs:
        r = table[cfg]
        print(f"{cfg:<8} {r['Part_A']:>7.1f}% {r['Part_B']:>7.1f}% {r['Part_C']:>7.1f}% {r['Part_ALL']:>8.1f}%")

    da = table["D"]["Part_ALL"] - table["A"]["Part_ALL"]
    print(f"\nD-A (Qwen3 judge): {da:+.1f}pp")

    output = {
        "description": f"Open-source judge replication ({JUDGE_MODEL})",
        "judge_model": JUDGE_MODEL,
        "note": "Re-judges existing GPT-4o-mini reader predictions with open-source judge",
        "table": table,
        "da_delta": da,
    }
    json.dump(output, open(OUT_FILE, "w"), ensure_ascii=False, indent=2)
    print(f"Saved to {OUT_FILE}")


if __name__ == "__main__":
    main()
