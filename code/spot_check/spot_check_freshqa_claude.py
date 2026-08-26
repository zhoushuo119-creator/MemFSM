#!/usr/bin/env python3
"""spot_check_freshqa_claude.py — FreshQA v2 cross-LLM validation.

Subset: first 150 FreshQA v2 questions (deterministic). Runs MemFSM D config
(full FSM: superseded filter + TNR half-life scoring) with both Claude (new
endpoint) and old endpoint for answer generation on SAME retrieval context,
enabling paired bootstrap Δ. Judge kept on old endpoint.

Uses the frozen old-answer cache for reproducibility.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, random, time, csv
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

from llm_adapter import call_claude, call_old

N_SPOT = 150
TOP_K = 3
COSINE_COARSE = 0.70
TNR_ALPHA = 0.3

OUT = Path(f"{_REPO}/results/spot_check/spot_check_freshqa_claude.json")
FROZEN_CACHE = Path(f"{_REPO}/data/freshqa_old_answer_cache_FROZEN.json")


print("Loading Contriever...", flush=True)
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("facebook/contriever-msmarco")
def embed(texts):
    if not texts:
        return np.array([]).reshape(0, 768)
    embs = encoder.encode(texts, show_progress_bar=False)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / (norms + 1e-8)
print("  OK", flush=True)


def load_freshqa():
    for p in [Path(f"{_REPO}/data/freshqa.csv"),
              Path(f"{_REPO}/data/freshqa.csv")]:
        if p.exists():
            fpath = p
            break
    with open(fpath) as f:
        rows = list(csv.reader(f))
    header, data_start = None, 0
    for i, row in enumerate(rows):
        if row and row[0] == "id":
            header = row; data_start = i + 1; break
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


def subem(pred, exp):
    return str(exp or "").lower().strip() in (pred or "").lower().strip()


def judge(pred, gt, q, caller):
    if subem(pred, gt):
        return True
    out = caller([{"role": "user", "content":
        f"Question: {q}\nExpected: {gt}\nActual: {pred}\nSame meaning? YES or NO:"}],
        max_tokens=5, temperature=0.0)
    return "YES" in out.upper()


def generate_answer(question, ctx_lines, caller):
    ctx = "\n".join(ctx_lines)
    system = ("Answer the user's question concisely using the provided memory entries. "
              "If entries conflict, prefer the most recent. Keep it short.")
    user = f"Memory entries:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    return caller([{"role": "user", "content": user}],
                  max_tokens=80, temperature=0.0, system=system)


def main():
    data = load_freshqa()
    data = data[:N_SPOT]
    frozen = json.load(open(FROZEN_CACHE))
    print(f"FreshQA spot-check: first {len(data)} questions, "
          f"frozen cache {len(frozen)} entries", flush=True)

    per_case = []
    t0 = time.time()
    cur_date_str = "2025-04-15"

    # Distractor pool for this eval (consistent with paper setup: 5 distractors
    # per question from frozen pool, deterministic per qid)
    all_pool = data  # within first N; paper uses all_pool = full dataset
    full_dataset = load_freshqa()

    for ii, item in enumerate(data):
        q = item["question"]; ans = item["answer"]; ft = item["fact_type"]; qid = item["id"]

        old = ""
        if ft != "never-changing":
            key = f"{q}||{ans}"
            old = frozen.get(key, "")

        rng = random.Random(f"freshqa_distractor_{qid}")
        pool = [d for d in full_dataset if d["id"] != qid]
        distractors = rng.sample(pool, 5)

        # Build memory pool: new fact + old fact (if applicable) + 5 distractors
        mem_entries = []
        if old and ft != "never-changing":
            mem_entries.append({"text": f"[2023-06-01] Q: {q}  A: {old}", "age": 700})
        mem_entries.append({"text": f"[2025-04-01] Q: {q}  A: {ans}", "age": 14})
        for d in distractors:
            mem_entries.append({"text": f"[2025-01-01] Q: {d['question']}  A: {d['answer']}", "age": 100})

        embs = embed([m["text"] for m in mem_entries])
        q_emb = embed([q])[0]
        scores = np.dot(embs, q_emb)

        # D config: TNR scoring with half-life. Use simple half-life heuristic:
        # fast=30d, slow=180d, never=inf. For distractors unknown → 180d default.
        halflives = []
        for m in mem_entries:
            t = m["text"]
            if ft == "fast-changing" and f"A: {ans}" in t:
                halflives.append(30)
            elif ft == "slow-changing" and f"A: {ans}" in t:
                halflives.append(180)
            elif ft == "never-changing":
                halflives.append(10_000)
            else:
                halflives.append(180)
        halflives = np.array(halflives, dtype=np.float32)
        ages = np.array([m["age"] for m in mem_entries], dtype=np.float32)
        # TNR: multiplicative time-decay on semantic score
        penalty = np.exp(-TNR_ALPHA * ages / halflives)
        adjusted = scores * penalty

        # Superseded: if old + new fact both match same qid, drop old
        # (paper's event-triggered invalidation)
        new_idx = len(mem_entries) - 1 - 5  # new fact is at position after old
        if old and ft != "never-changing":
            # old at index 0, new at index 1
            adjusted[0] = -np.inf

        top_idxs = np.argsort(-adjusted)[:TOP_K]
        ctx_lines = [f"- {mem_entries[i]['text']}" for i in top_idxs]

        ans_claude = generate_answer(q, ctx_lines, call_claude)
        ok_claude = judge(ans_claude, ans, q, call_old)
        ans_old = generate_answer(q, ctx_lines, call_old)
        ok_old = judge(ans_old, ans, q, call_old)

        per_case.append({
            "qid": qid, "fact_type": ft,
            "D_claude_correct": int(ok_claude),
            "D_old_correct": int(ok_old),
            "answer_claude": ans_claude[:200],
            "answer_old": ans_old[:200],
        })

        if (ii + 1) % 25 == 0:
            n = len(per_case)
            cc = sum(p["D_claude_correct"] for p in per_case)
            co = sum(p["D_old_correct"] for p in per_case)
            elapsed = time.time() - t0
            print(f"  [{ii+1}/{len(data)}] Claude={cc/n*100:.1f}%  Old={co/n*100:.1f}%  "
                  f"({elapsed/(ii+1):.1f}s/case)", flush=True)

    # Summary
    buckets = defaultdict(lambda: {"claude": [], "old": []})
    for p in per_case:
        for k in ["_all", p["fact_type"]]:
            buckets[k]["claude"].append(p["D_claude_correct"])
            buckets[k]["old"].append(p["D_old_correct"])
    summary = {}
    for k, v in buckets.items():
        n = len(v["claude"]); cc = sum(v["claude"]); co = sum(v["old"])
        summary[k] = {
            "n": n,
            "D_claude_pct": round(cc / n * 100, 2) if n else 0,
            "D_old_pct": round(co / n * 100, 2) if n else 0,
        }

    out = {
        "llm_claude": "claude-opus-4-7",
        "llm_old": "gpt-4o-mini",
        "n_cases": len(per_case),
        "summary": summary,
        "per_case": per_case,
    }
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'='*72}\n  FreshQA v2 paired cross-LLM spot-check\n{'='*72}")
    for k in ["_all", "fast-changing", "slow-changing", "never-changing"]:
        if k in summary:
            s = summary[k]
            d = s['D_claude_pct'] - s['D_old_pct']
            print(f"  {k:<20} n={s['n']:>3}  Claude={s['D_claude_pct']:>5.1f}%  "
                  f"Old={s['D_old_pct']:>5.1f}%  Δ={d:>+5.1f}pp")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
