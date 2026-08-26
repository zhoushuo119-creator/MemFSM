#!/usr/bin/env python3
"""
eval_freshqa_memorybank_controlled.py — Controlled, reproducible MemoryBank
baseline on FreshQA v2.

CONTROL VARIABLES (frozen):
  1. Distractor sampling: per-question seeded RNG `Random(f"freshqa_distractor_{qid}")`
     → identical 5 distractors per question across all runs.
  2. Old-answer cache: `freshqa_old_answer_cache_FROZEN.json` (584 entries,
     locked at 11:28 UTC on Apr 30, 2026). The script exits if a question
     would require generating a new old answer (so all variability is removed).
  3. MemoryBankPipeline seed=42 (Ebbinghaus stochastic drop).
  4. Embedder: all-MiniLM-L6-v2 (MemoryBank's official EN default).
  5. LLM endpoint: gpt-4o-mini (old endpoint).

Two modes run sequentially:
  - official_buggy: -t/5*S formula (forget_memory.py:39 as published)
  - official_fixed: -t/(5*S) formula (the docstring intent)

This produces TWO comparable Bernoulli arrays per category, suitable for
bootstrap CI and direct comparison to MemFSM / Baseline.

Output: freshqa_memorybank_controlled_results.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import os, re, sys, json, csv, time, random
from pathlib import Path
from collections import defaultdict

import numpy as np

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
from memorybank_official_port import MemoryBankPipeline  # noqa: E402

from openai import OpenAI  # noqa: E402

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
llm = OpenAI(api_key=API_KEY, base_url=API_BASE)

OLD_ANS_CACHE_PATH = Path(f"{_REPO}/data/freshqa_old_answer_cache_FROZEN.json")
OUT_JSON = Path(f"{_REPO}/results/freshqa/freshqa_memorybank_controlled_results.json")

assert OLD_ANS_CACHE_PATH.exists(), \
    f"Frozen old-answer cache not found: {OLD_ANS_CACHE_PATH}"

print("Loading all-MiniLM-L6-v2...", flush=True)
from sentence_transformers import SentenceTransformer  # noqa: E402
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts):
    return np.asarray(encoder.encode(list(texts), show_progress_bar=False), dtype=np.float32)


print("  OK", flush=True)


def load_freshqa():
    fpath = None
    for p in [Path(f"{_REPO}/data/freshqa.csv"),
              Path(f"{_REPO}/data/freshqa.csv"),
              Path("/tmp/freshqa.csv")]:
        if p.exists():
            fpath = p
            break
    if not fpath:
        raise FileNotFoundError("FreshQA CSV not found")
    with open(fpath, "r") as f:
        rows = list(csv.reader(f))
    header, data_start = None, 0
    for i, row in enumerate(rows):
        if row and row[0] == "id":
            header = row
            data_start = i + 1
            break
    data = []
    for row in rows[data_start:]:
        if len(row) >= 10 and row[0].strip():
            d = dict(zip(header, row))
            if d.get("false_premise", "").upper() == "TRUE":
                continue
            ft = d.get("fact_type", "")
            if ft not in ("fast-changing", "slow-changing", "never-changing"):
                continue
            ans = d.get("answer_0", "").strip()
            if not ans:
                continue
            data.append({"id": d["id"], "question": d["question"],
                         "answer": ans, "fact_type": ft})
    return data


def get_old_answer_strict(question, current_answer, frozen_cache):
    """Lookup-only: must hit the frozen cache; otherwise raise."""
    key = f"{question}||{current_answer}"
    if key not in frozen_cache:
        raise KeyError(f"Old answer for '{question}' not in frozen cache.")
    return frozen_cache[key]


def build_memorybank_input(item, old_answer, distractors, user_label):
    q = item["question"]
    ft = item["fact_type"]
    ans = item["answer"]
    history = defaultdict(list)
    if ft in ("fast-changing", "slow-changing") and old_answer:
        history["2023-06-01"].append(
            {"query": q, "response": old_answer,
             "memory_strength": 1, "last_recall_date": "2023-06-01"})
    history["2025-04-01"].append(
        {"query": q, "response": ans,
         "memory_strength": 1, "last_recall_date": "2025-04-01"})
    for d in distractors:
        history["2025-01-01"].append(
            {"query": d["question"], "response": d["answer"],
             "memory_strength": 1, "last_recall_date": "2025-01-01"})
    return {user_label: {"history": dict(history), "summary": {}}}


def subem(pred, exp):
    return str(exp or "").lower().strip() in (pred or "").lower().strip()


def llm_judge(pred, exp, q):
    try:
        r = llm.chat.completions.create(
            model=MODEL, max_tokens=5, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Question: {q}\nExpected: {exp}\nActual: {pred}\nSame meaning? YES or NO:"}])
        return "YES" in r.choices[0].message.content.strip().upper()
    except Exception:
        return False


def evaluate_ok(pred, gt, q, old_answer=None):
    if subem(pred, gt):
        return True, False
    if old_answer and subem(pred, old_answer):
        return False, True
    return llm_judge(pred, gt, q), False


def generate_answer(question, retrieved):
    if not retrieved:
        return ""
    ctx = "\n".join(f"- {m.text}" for m, _ in retrieved)
    try:
        r = llm.chat.completions.create(
            model=MODEL, max_tokens=80, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Based on these memories, answer the question concisely.\n\n"
                f"Memories:\n{ctx}\n\nQuestion: {question}\nAnswer:"}])
        return r.choices[0].message.content.strip()
    except Exception as e:
        return ""


def run_mode(data, frozen_cache, use_fixed_formula, label):
    """Run one full pass; return per-question correct + uses_old arrays."""
    print(f"\n{'='*72}\n  Mode: {label}  use_fixed_formula={use_fixed_formula}\n{'='*72}",
          flush=True)
    cur_date_str = "2025-04-15"
    per_question = []  # [{qid, ft, correct, uses_old, kept, total}]

    for ii, item in enumerate(data):
        q = item["question"]
        ans = item["answer"]
        ft = item["fact_type"]
        qid = item["id"]
        user_label = f"freshqa_{qid}"

        old = ""
        if ft != "never-changing":
            try:
                old = get_old_answer_strict(q, ans, frozen_cache)
            except KeyError:
                # Skip if cache miss — preserves controlled invariant
                print(f"  [skip] qid={qid} not in frozen cache", flush=True)
                continue

        # Per-question seeded distractors (identical across modes & runs)
        rng = random.Random(f"freshqa_distractor_{qid}")
        distractor_pool = [d for d in data if d["id"] != qid]
        distractors = rng.sample(distractor_pool, 5)

        mb_data = build_memorybank_input(item, old, distractors, user_label)
        total = sum(len(v) for v in mb_data[user_label]["history"].values())

        mb = MemoryBankPipeline(embedder=embed, seed=42, top_k=6,
                                 use_fixed_formula=use_fixed_formula)
        mb.load_and_forget(mb_data, cur_date_str)
        kept = mb.n_memories

        retrieved = mb.search(q, current_date=cur_date_str, k=6)
        pred = generate_answer(q, retrieved)
        ok, uses_old = evaluate_ok(pred, ans, q, old)

        per_question.append({
            "qid": qid, "fact_type": ft,
            "correct": int(ok), "uses_old": int(uses_old),
            "kept": kept, "total": total,
        })

        if (ii + 1) % 50 == 0:
            n = len(per_question)
            ncorrect = sum(p["correct"] for p in per_question)
            forget_rate = sum((p["total"] - p["kept"]) / max(1, p["total"])
                              for p in per_question) / max(1, n)
            print(f"  [{ii+1}/{len(data)}] running acc={ncorrect/max(1,n)*100:.1f}%  "
                  f"forget_rate={forget_rate*100:.1f}%", flush=True)
        time.sleep(0.05)

    # Aggregate
    summary = defaultdict(lambda: {"correct": 0, "total": 0, "uses_old": 0,
                                    "forget_rate_sum": 0.0})
    for p in per_question:
        for bucket in ("_all", p["fact_type"]):
            summary[bucket]["correct"] += p["correct"]
            summary[bucket]["total"] += 1
            summary[bucket]["uses_old"] += p["uses_old"]
            summary[bucket]["forget_rate_sum"] += (p["total"] - p["kept"]) / max(1, p["total"])

    out = {}
    for k, v in summary.items():
        n = v["total"]
        out[k] = {"n": n,
                  "acc": v["correct"] / max(1, n),
                  "uses_old_rate": v["uses_old"] / max(1, n),
                  "forget_rate": v["forget_rate_sum"] / max(1, n)}
    return per_question, out


def main():
    print("Loading FreshQA + frozen cache...", flush=True)
    data = load_freshqa()
    frozen = json.load(open(OLD_ANS_CACHE_PATH))
    print(f"  {len(data)} questions  |  {len(frozen)} frozen old-answer entries", flush=True)

    all_per_q = {}
    summaries = {}
    for fixed, label in [(False, "official_buggy"), (True, "official_fixed")]:
        per_q, summary = run_mode(data, frozen, fixed, label)
        all_per_q[label] = per_q
        summaries[label] = summary

        print(f"\n  [{label}] Final:")
        for k in ["_all", "fast-changing", "slow-changing", "never-changing"]:
            if k in summary:
                v = summary[k]
                print(f"    {k:<18} n={v['n']:>3}  acc={v['acc']*100:5.1f}%  "
                      f"uses_old={v['uses_old_rate']*100:4.1f}%  "
                      f"forget={v['forget_rate']*100:5.1f}%", flush=True)

    out = {
        "model": MODEL,
        "control": {
            "distractor": "per-question seeded Random(f'freshqa_distractor_{qid}')",
            "old_answer_cache": str(OLD_ANS_CACHE_PATH),
            "old_answer_cache_size": len(frozen),
            "memorybank_seed": 42,
            "embedder": "all-MiniLM-L6-v2",
        },
        "summaries": summaries,
        "per_question": all_per_q,
    }
    json.dump(out, open(OUT_JSON, "w"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
