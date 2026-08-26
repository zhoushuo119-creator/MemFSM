#!/usr/bin/env python3
"""
Mixed-workload evaluation for §6.5 figure.

Part C 100 cases x ratio rho in {100:0, 75:25, 50:50, 25:75, 0:100} x Config {A, D, E}
rho = current:historical ratio

Uses Hard10 distractors, 3-judge scoring.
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

sys.path.insert(0, f"{_REPO}/code/spot_check")
from llm_adapter import call

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem.json")
PC_FILE = Path(f"{_REPO}/results/validmem/validmem_eval_v1_1_per_case.json")
FSM_FILE = Path(f"{_REPO}/results/validmem/validmem_fsm.json")
S1_FILE = Path(f"{_REPO}/results/validmem/s1_multisource_answers.json")
OUT_FILE = Path(f"{_REPO}/results/validmem/mixed_workload_figure.json")

N_DISTRACTORS = 10
SEED = 42
READER = "old"
JUDGES = ["old", "sonnet", "gpt4o"]
RATIOS = [(100, 0), (75, 25), (50, 50), (25, 75), (0, 100)]

SYSTEM = ("Answer the user's question using the provided memory facts. "
          "If facts conflict, prefer the newer one (higher day number). "
          "If a fact has an expiration date/period and the current day is past it, "
          "state that the information has expired. "
          "If no relevant fact exists, say so. Keep the answer short.")

JUDGE_PROMPT = """Grade this memory-QA prediction.
Question: {query}
Expected answer: {expected}
Prediction: {prediction}
Does the prediction convey the correct answer? Accept paraphrases/synonyms.
If expected is "expired" and prediction says info is outdated/ended/no longer valid, that's correct.
Reply one word: YES or NO"""


def judge_3way(prediction, expected, query):
    votes = {}
    for judge in JUDGES:
        prompt = JUDGE_PROMPT.format(query=query, expected=expected, prediction=prediction[:300])
        ans = call(judge, [{"role": "user", "content": prompt}], max_tokens=5, temperature=0.0)
        votes[judge] = "YES" in (ans or "").upper()
        time.sleep(0.1)
    return sum(votes.values()) >= 2


def gen_answer(ctx_facts, query):
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    return call(READER, [{"role": "user", "content": f"Memory facts:\n{ctx}\n\nQuestion: {query}\nAnswer:"}],
                max_tokens=30, temperature=0.0, system=SYSTEM)


def main():
    data = json.load(open(DATA_FILE))
    pc_data = json.load(open(PC_FILE))
    fsm_data = json.load(open(FSM_FILE))
    s1_data = json.load(open(S1_FILE))

    memories = {m["mem_id"]: m for m in data["memories"]}
    case_meta = {c["id"]: c for c in data["cases"]}
    pc_by_id = {c["id"]: c for c in pc_data["per_case"]}
    fsm_by_id = {c["id"]: c for c in fsm_data["per_case"]}
    s1_by_id = {r["id"]: r for r in s1_data["results"]}

    domain_pool = defaultdict(list)
    for m in data["memories"]:
        domain_pool[m.get("domain", "")].append(m)

    rng = random.Random(SEED)

    # Split Part C into current and historical
    part_c = [c for c in data["cases"] if c["part"] == "C"]
    current_cases = [c for c in part_c if c.get("subcategory") != "historical_query"]
    historical_cases = [c for c in part_c if c.get("subcategory") == "historical_query"]
    print(f"Part C: {len(current_cases)} current, {len(historical_cases)} historical", flush=True)

    # Cache: pre-compute answers for all Part C cases under each config
    # to avoid re-running for each ratio
    configs = {"A": {}, "D": {}, "E": {}}

    print("Pre-computing answers for all configs...", flush=True)
    for ci, case in enumerate(part_c):
        cid = case["id"]
        meta = case_meta[cid]
        pc = pc_by_id.get(cid, {})
        fsm = fsm_by_id.get(cid, {})
        s1 = s1_by_id.get(cid, {})
        expected = s1.get("consensus") or meta["expected_answer"]

        case_all = set()
        for key in ["ground_truth", "superseded_decoys", "expired_decoys", "irrelevant_decoys"]:
            case_all.update(meta.get(key, []))

        domain = meta.get("domain", "")
        cands = [m for m in domain_pool.get(domain, []) if m["mem_id"] not in case_all]
        distrs = rng.sample(cands, min(N_DISTRACTORS, len(cands)))
        distr_descs = [m["description"] for m in distrs]

        for cfg_name, retr_source in [("A", pc), ("D", pc), ("E", fsm)]:
            if cfg_name in ("A", "D"):
                retr = retr_source.get("configs", {}).get(cfg_name, {}).get("retrieved", [])
            else:
                retr = retr_source.get("retrieved", [])
            ctx = [memories[mid]["description"] for mid in retr if mid in memories]
            ctx_hard = ctx + distr_descs
            rng_local = random.Random(SEED + ci)
            rng_local.shuffle(ctx_hard)

            ans = gen_answer(ctx_hard, meta["query"])
            time.sleep(0.15)
            ok = judge_3way(ans, expected, meta["query"])

            configs[cfg_name][cid] = {"answer": ans, "correct": int(ok),
                                       "intent": "historical" if meta.get("subcategory") == "historical_query" else "current"}

        if (ci + 1) % 25 == 0:
            print(f"  [{ci+1}/100] pre-computed", flush=True)

    # Now compute accuracy at each ratio
    print("\nComputing mixed-workload accuracies...", flush=True)
    results = {}

    for cur_pct, hist_pct in RATIOS:
        ratio_key = f"{cur_pct}:{hist_pct}"
        n_cur = int(len(current_cases) * cur_pct / 100)
        n_hist = int(len(historical_cases) * hist_pct / 100)

        # Sample
        rng_ratio = random.Random(SEED + cur_pct)
        sampled_cur = rng_ratio.sample(current_cases, min(n_cur, len(current_cases)))
        sampled_hist = rng_ratio.sample(historical_cases, min(n_hist, len(historical_cases)))
        sampled = sampled_cur + sampled_hist

        if not sampled:
            continue

        ratio_result = {}
        for cfg in ["A", "D", "E"]:
            correct = sum(configs[cfg][c["id"]]["correct"] for c in sampled)
            n = len(sampled)
            ratio_result[cfg] = round(100 * correct / n, 2)

        results[ratio_key] = {"n": len(sampled), **ratio_result}
        print(f"  {ratio_key} (n={len(sampled)}): A={ratio_result['A']}% D={ratio_result['D']}% E={ratio_result['E']}%")

    output = {
        "description": "Mixed-workload evaluation for figure",
        "protocol": "Hard10, 3-judge, Part C",
        "ratios": results,
        "configs_per_case": {cfg: {cid: v for cid, v in cases.items()} for cfg, cases in configs.items()},
    }
    json.dump(output, open(OUT_FILE, "w"), ensure_ascii=False, indent=2)
    print(f"\nSaved to {OUT_FILE}")


if __name__ == "__main__":
    main()
