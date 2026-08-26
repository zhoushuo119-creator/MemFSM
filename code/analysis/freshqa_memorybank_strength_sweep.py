#!/usr/bin/env python3
"""
freshqa_memorybank_strength_sweep.py — sweep MemoryBank memory_strength
over {0.5, 1.0, 2.0, 5.0} on FreshQA (both buggy and fixed formulas)
to show the forget-rate / acc profile is not a bad-default artifact.

Reuses the frozen cache + same pipeline + same seed as
eval_freshqa_memorybank_controlled.py, only varies memory_strength.

Output: freshqa_memorybank_strength_sweep.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import sys
import json
import time
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, f"{_REPO}/code/eval")
sys.path.insert(0, f"{_REPO}/code/baselines")

import eval_freshqa_memorybank_controlled as c  # noqa: E402
from memorybank_official_port import MemoryBankPipeline  # noqa: E402

OUT = Path(f"{_REPO}/results/freshqa/freshqa_memorybank_strength_sweep.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

STRENGTH_VALUES = [0.5, 1.0, 2.0, 5.0]
FIXED_LABEL = [(False, "official_buggy"), (True, "official_fixed")]


def build_input_with_strength(item, old_answer, distractors, user_label, strength):
    q = item["question"]
    ft = item["fact_type"]
    ans = item["answer"]
    history = defaultdict(list)
    if ft in ("fast-changing", "slow-changing") and old_answer:
        history["2023-06-01"].append(
            {"query": q, "response": old_answer,
             "memory_strength": strength, "last_recall_date": "2023-06-01"})
    history["2025-04-01"].append(
        {"query": q, "response": ans,
         "memory_strength": strength, "last_recall_date": "2025-04-01"})
    for d in distractors:
        history["2025-01-01"].append(
            {"query": d["question"], "response": d["answer"],
             "memory_strength": strength, "last_recall_date": "2025-01-01"})
    return {user_label: {"history": dict(history), "summary": {}}}


def run_one(data, frozen, use_fixed, strength, label):
    per_q = []
    for ii, item in enumerate(data):
        qid = item["id"]
        q = item["question"]
        ft = item["fact_type"]
        ans = item["answer"]
        cur_date_str = "2025-04-15"
        user_label = f"u_{qid}"

        if ft in ("fast-changing", "slow-changing"):
            try:
                old = c.get_old_answer_strict(q, ans, frozen)
            except KeyError:
                continue
        else:
            old = None

        rng = random.Random(f"freshqa_distractor_{qid}")
        distractor_pool = [d for d in data if d["id"] != qid]
        distractors = rng.sample(distractor_pool, 5)

        mb_data = build_input_with_strength(item, old, distractors, user_label, strength)
        total = sum(len(v) for v in mb_data[user_label]["history"].values())

        mb = MemoryBankPipeline(embedder=c.embed, seed=42, top_k=6,
                                 use_fixed_formula=use_fixed)
        mb.load_and_forget(mb_data, cur_date_str)
        kept = mb.n_memories

        retrieved = mb.search(q, current_date=cur_date_str, k=6)
        pred = c.generate_answer(q, retrieved)
        ok, uses_old = c.evaluate_ok(pred, ans, q, old)
        per_q.append({"qid": qid, "fact_type": ft,
                       "correct": int(ok), "uses_old": int(uses_old),
                       "kept": kept, "total": total})
        if (ii + 1) % 50 == 0:
            n = len(per_q)
            acc = sum(p["correct"] for p in per_q) / max(1, n)
            fr = sum((p["total"]-p["kept"])/max(1,p["total"]) for p in per_q) / max(1, n)
            print(f"  [{label} s={strength}] [{ii+1}/{len(data)}] "
                  f"acc={acc*100:.1f}% forget={fr*100:.1f}%", flush=True)
        time.sleep(0.03)

    # Aggregate
    summary = defaultdict(lambda: {"correct": 0, "total": 0, "uses_old": 0, "forget_sum": 0.0})
    for p in per_q:
        for b in ("_all", p["fact_type"]):
            summary[b]["correct"] += p["correct"]
            summary[b]["total"] += 1
            summary[b]["uses_old"] += p["uses_old"]
            summary[b]["forget_sum"] += (p["total"]-p["kept"])/max(1,p["total"])
    out = {}
    for k, v in summary.items():
        n = v["total"]
        out[k] = {"n": n, "acc": v["correct"]/max(1,n),
                  "uses_old_rate": v["uses_old"]/max(1,n),
                  "forget_rate": v["forget_sum"]/max(1,n)}
    return per_q, out


def main():
    print("Loading FreshQA + frozen cache...", flush=True)
    data = c.load_freshqa()
    frozen = json.load(open(c.OLD_ANS_CACHE_PATH))
    print(f"  {len(data)} questions", flush=True)

    all_per_q = {}
    all_summary = {}
    for use_fixed, label in FIXED_LABEL:
        for s in STRENGTH_VALUES:
            key = f"{label}_strength{s}"
            print(f"\n== {key} ==", flush=True)
            per_q, summary = run_one(data, frozen, use_fixed, s, label)
            all_per_q[key] = per_q
            all_summary[key] = summary
            # Incremental save
            OUT.write_text(json.dumps({
                "sweep_values": STRENGTH_VALUES,
                "summary": all_summary, "per_question": all_per_q,
            }, indent=2, ensure_ascii=False))
            print(f"  saved checkpoint → {OUT}")

    print("\n==== Sweep table ====")
    print(f"{'key':40s} {'acc_all':>8} {'forget_all':>10}")
    for k, s in all_summary.items():
        if "_all" in s:
            v = s["_all"]
            print(f"{k:40s} {v['acc']*100:>7.1f}% {v['forget_rate']*100:>9.1f}%")

    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
