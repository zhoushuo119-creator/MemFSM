#!/usr/bin/env python3
"""
Threshold ablation on ValidMem v2 (fixed current_day).
Rerun Config D at cosine thresholds {0.60, 0.80}; threshold 0.70 is from v2.
Only D changes with threshold (two-stage conflict detection uses it);
A/B/C are unaffected or already covered.

Saves:
  memfsm/results/validmem_threshold_ablation.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import sys
import time
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, f"{_REPO}/code/eval")
import eval_validmem as em

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem_preqc.json")
V2_FILE = Path(f"{_REPO}/results/validmem_eval_v2.json")
OUT_FILE = Path(f"{_REPO}/results/validmem_threshold_ablation.json")

TOP_K = 10
IRRELEVANT_NOISE_K = 15
THRESHOLDS = [0.60, 0.80, 0.90]  # 0.70 comes from v2

random.seed(42)


def detect_conflicts_at(mems, embs, cache_file, threshold):
    """Copy of em.detect_conflicts but with explicit threshold."""
    from collections import defaultdict as dd
    superseded = set()
    if len(mems) < 2:
        return superseded
    entities = []
    for m in mems:
        ce = m.get("conflict_entity")
        entities.append(str(ce).lower().strip() if ce else em.extract_entity_regex(m["description"]))
    groups = dd(list)
    for i, e in enumerate(entities):
        groups[e].append(i)
    candidates = []
    for e, idxs in groups.items():
        if len(idxs) < 2:
            continue
        subE = embs[idxs]
        sim = np.dot(subE, subE.T)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if sim[a][b] > threshold and mems[idxs[a]]["description"] != mems[idxs[b]]["description"]:
                    candidates.append((idxs[a], idxs[b]))
    cache = em.load_cache(cache_file)
    for i, j in candidates:
        if em.llm_check_contradiction(mems[i]["description"], mems[j]["description"], cache):
            older = i if int(mems[i].get("created_day", 0)) < int(mems[j].get("created_day", 0)) else j
            superseded.add(older)
    em.save_cache(cache, cache_file)
    return superseded, len(candidates)


def run_one_threshold(threshold, cases, memories_by_id, all_mem_ids):
    print(f"\n===== Threshold = {threshold} =====")
    totals = {
        "A": {"n": 0, "correct_D": 0, "gt_no_sup_D": 0},
        "B": {"n": 0, "correct_D": 0, "gt_no_exp_D": 0},
        "C": {"n": 0, "correct_D": 0},
        "ALL": {"n": 0, "correct_D": 0},
    }
    per_case = []
    tot_candidates = 0
    tot_superseded = 0

    t0 = time.time()
    for ci, case in enumerate(cases):
        part = case["part"]
        cd = int(case["current_day"])
        query = case["query"]
        expected = case["expected_answer"]
        gt = set(case.get("ground_truth", []))
        sup_dc = set(case.get("superseded_decoys", []))
        exp_dc = set(case.get("expired_decoys", []))
        irr_dc = set(case.get("irrelevant_decoys", []))

        pool = set(gt | sup_dc | exp_dc | irr_dc)
        others = [m for m in all_mem_ids if m not in pool]
        random.shuffle(others)
        pool |= set(others[:IRRELEVANT_NOISE_K])

        mems, mem_ids = [], []
        for mid in pool:
            if mid in memories_by_id:
                mems.append(memories_by_id[mid])
                mem_ids.append(mid)
        if not mems:
            continue

        descs = [m["description"] for m in mems]
        embs = em.encode(descs)
        q_emb = em.encode([query])[0]

        superseded_local, n_cand = detect_conflicts_at(mems, embs, em.SHARED_CACHE, threshold)
        tot_candidates += n_cand
        tot_superseded += len(superseded_local)

        # Config D: full MemFSM (type-aware + expired + superseded)
        idxs = em.retrieve(mems, embs, q_emb, cd, "D", superseded_local)
        retrieved = [mem_ids[i] for i in idxs]
        ans = em.generate_answer([descs[i] for i in idxs], query)
        ok, kw = em.judge_correct(ans, expected, case.get("wrong_answers", []), case)
        per_case.append({"id": case["id"], "part": part, "correct": ok,
                         "keyword": kw, "retrieved": retrieved, "n_superseded": len(superseded_local)})

        totals[part]["correct_D"] += int(ok)
        totals["ALL"]["correct_D"] += int(ok)
        if part == "A" and ok and all(rid not in sup_dc for rid in retrieved):
            totals["A"]["gt_no_sup_D"] += 1
        if part == "B" and ok and all(rid not in exp_dc for rid in retrieved):
            totals["B"]["gt_no_exp_D"] += 1
        totals[part]["n"] += 1
        totals["ALL"]["n"] += 1

        if (ci + 1) % 20 == 0:
            elapsed = time.time() - t0
            rate = (ci + 1) / elapsed
            eta = (len(cases) - (ci + 1)) / max(rate, 1e-6)
            print(f"  [{ci+1}/{len(cases)}] D={totals['ALL']['correct_D']} "
                  f"cand_so_far={tot_candidates} sup_so_far={tot_superseded} "
                  f"ETA={eta/60:.0f}min")
            em.save_judge_cache()

    em.save_judge_cache()

    def pct(c, n):
        return round(100.0 * c / n, 1) if n else 0.0

    return {
        "threshold": threshold,
        "total_candidates_all_cases": tot_candidates,
        "total_superseded_all_cases": tot_superseded,
        "per_part": {p: {"n": totals[p]["n"],
                          "D_correct": totals[p]["correct_D"],
                          "D_pct": pct(totals[p]["correct_D"], totals[p]["n"])}
                      for p in "ABC"},
        "overall": {"correct": totals["ALL"]["correct_D"],
                     "pct": pct(totals["ALL"]["correct_D"], totals["ALL"]["n"])},
        "CRR_D": {"correct": totals["A"]["gt_no_sup_D"],
                   "pct": pct(totals["A"]["gt_no_sup_D"], totals["A"]["n"])},
        "EAR_D": {"correct": totals["B"]["gt_no_exp_D"],
                   "pct": pct(totals["B"]["gt_no_exp_D"], totals["B"]["n"])},
        "per_case": per_case,
    }


def main():
    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    all_mem_ids = list(memories_by_id.keys())
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} cases")

    # Pull threshold=0.70 results from v2
    results = {}
    if V2_FILE.exists():
        v2 = json.load(open(V2_FILE))
        v2s = v2["summary"]
        results["0.70"] = {
            "threshold": 0.70,
            "source": "validmem_eval_v2.json",
            "per_part": {p: {"n": v2s["per_part"][p]["n"],
                              "D_correct": v2s["per_part"][p]["D"]["correct"],
                              "D_pct": v2s["per_part"][p]["D"]["pct"]}
                          for p in "ABC"},
            "overall": v2s["overall"]["D"],
            "CRR_D": v2s["CRR_partA"]["D"],
            "EAR_D": v2s["EAR_partB"]["D"],
        }

    for t in THRESHOLDS:
        r = run_one_threshold(t, cases, memories_by_id, all_mem_ids)
        results[f"{t:.2f}"] = r
        with open(OUT_FILE, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    # Final summary
    print("\n" + "=" * 78)
    print(f"{'Threshold':<10} {'#cands':>9} {'#superseded':>12} {'A%':>6} {'B%':>6} {'C%':>6} {'ALL%':>7} {'CRR%':>6} {'EAR%':>6}")
    print("-" * 78)
    for key in ["0.60", "0.70", "0.80"]:
        if key not in results:
            continue
        r = results[key]
        ca = r.get("total_candidates_all_cases", "-")
        sup = r.get("total_superseded_all_cases", "-")
        a = r["per_part"]["A"]["D_pct"]; b = r["per_part"]["B"]["D_pct"]; c = r["per_part"]["C"]["D_pct"]
        ov = r["overall"]["pct"]
        crr = r["CRR_D"]["pct"]; ear = r["EAR_D"]["pct"]
        print(f"{key:<10} {str(ca):>9} {str(sup):>12} {a:>5.1f}% {b:>5.1f}% {c:>5.1f}% {ov:>6.1f}% {crr:>5.1f}% {ear:>5.1f}%")
    print("=" * 78)


if __name__ == "__main__":
    main()
