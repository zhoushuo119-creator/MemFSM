#!/usr/bin/env python3
"""
eval_longmemeval_memorybank_port.py — LongMemEval KU × MemoryBank baseline.

Uses `MemoryBankPipeline` (port of MemoryBank-SiliconFriend forget_memory.py).
Runs on the KU (knowledge-update) subset only — that's the 78 questions where
memory state management actually matters. Other question types are included
in the full 500 run for completeness but the headline number is KU F1.

Adapter:
    LongMemEval `haystack_sessions[i]` is a list of {role, content} turns on
    `haystack_dates[i]`. We convert each session to one MemoryBank date entry,
    where each user/assistant turn pair becomes one (query, response) dialog.
    Session date → MemoryBank date_str.

Eval: question -> retrieve top-6 -> GPT-4o-mini answer -> F1.

Two modes:
    --mode official   (default): runs the buggy-formula published pipeline
    --mode fixed      : runs the docstring-intended formula `-t/(5*S)`
    --mode both       : runs both, reports side-by-side
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import os, re, sys, json, time, argparse
from pathlib import Path
from datetime import datetime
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

LME_PATH = None
for p in [f"{_REPO}/data/longmemeval/longmemeval_oracle.json",
          f"{_REPO}/data/LongMemEval/data/longmemeval_oracle.json",
          f"{_REPO}/data/LongMemEval/data/longmemeval_s.json"]:
    if Path(p).exists():
        LME_PATH = p
        break
if LME_PATH is None:
    raise FileNotFoundError("LongMemEval data not found")

OUT_JSON = Path(f"{_REPO}/results/longmemeval/longmemeval_memorybank_port_results.json")

print("Loading all-MiniLM-L6-v2...", flush=True)
from sentence_transformers import SentenceTransformer  # noqa: E402
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts):
    return np.asarray(encoder.encode(list(texts), show_progress_bar=False), dtype=np.float32)


print("  OK", flush=True)


def parse_lme_date(d):
    """LongMemEval date format: '2023/05/20 (Sat) 02:21'."""
    try:
        return datetime.strptime(d.split(" (")[0], "%Y/%m/%d").date()
    except Exception:
        try:
            return datetime.strptime(d[:10], "%Y/%m/%d").date()
        except Exception:
            return None


def lme_to_memorybank(item, user_label):
    """haystack_sessions[i] + haystack_dates[i] → MemoryBank native JSON."""
    history = defaultdict(list)
    for session, date_raw in zip(item.get("haystack_sessions", []),
                                  item.get("haystack_dates", [])):
        dd = parse_lme_date(date_raw)
        if dd is None:
            continue
        ds = dd.isoformat()
        # Pair user turns with the next assistant turn
        turns = session if isinstance(session, list) else []
        i = 0
        while i < len(turns):
            u = turns[i]
            if u.get("role") != "user":
                i += 1
                continue
            a = turns[i + 1] if i + 1 < len(turns) and turns[i + 1].get("role") == "assistant" else None
            query = (u.get("content") or "").strip()
            response = (a.get("content") or "").strip() if a else ""
            if query or response:
                history[ds].append({"query": query, "response": response})
            i += 2 if a else 1
    return {user_label: {"history": dict(history), "summary": {}}}


def compute_f1(pred, gt):
    pt = set((pred or "").lower().strip().split())
    gt_t = set(str(gt or "").lower().strip().split())
    if not gt_t:
        return 1.0 if not pt else 0.0
    if not pt:
        return 0.0
    c = pt & gt_t
    if not c:
        return 0.0
    p, r = len(c) / len(pt), len(c) / len(gt_t)
    return 2 * p * r / (p + r)


def generate_answer(question, retrieved):
    if not retrieved:
        return ""
    ctx = "\n".join(f"- [{m.date}] {m.text}" for m, _ in retrieved)
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Answer the question based on these past conversation memories. Be concise.\n\n"
                f"Memories:\n{ctx}\n\nQuestion: {question}\nAnswer:"}])
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"    LLM error: {e}", flush=True)
        return ""


def run_mode(data, use_fixed_formula, label):
    print(f"\n{'='*72}\n  Mode: {label}  use_fixed_formula={use_fixed_formula}\n{'='*72}", flush=True)
    results = defaultdict(list)
    forget_stats = []

    for ii, item in enumerate(data):
        qid = item.get("question_id", f"q{ii}")
        qtype = item.get("question_type", "unknown")
        question = item.get("question", "")
        gt = item.get("answer", "")
        user_label = f"lme_{qid}"

        # Per-item current_date = question_date (when the user asks),
        # not a global default. This is the realistic "now" relative to
        # which MemoryBank should measure age.
        qdate_raw = item.get("question_date", "")
        qd = parse_lme_date(qdate_raw)
        if qd is None:
            qd = datetime(2024, 1, 1).date()
        cur_date_str = qd.isoformat()

        mb_data = lme_to_memorybank(item, user_label)
        total_mems = sum(len(v) for v in mb_data[user_label]["history"].values())
        if total_mems == 0:
            continue

        mb = MemoryBankPipeline(embedder=embed, seed=42, top_k=6,
                                 use_fixed_formula=use_fixed_formula)
        mb.load_and_forget(mb_data, cur_date_str)
        kept = mb.n_memories
        dropped = total_mems - kept
        forget_stats.append({
            "qid": qid, "qtype": qtype,
            "total": total_mems, "kept": kept,
            "forget_rate": dropped / max(1, total_mems),
        })

        retrieved = mb.search(question, current_date=cur_date_str, k=6)
        ans = generate_answer(question, retrieved)
        f1 = compute_f1(ans, gt)
        results[qtype].append(f1)
        results["_all"].append(f1)

        if (ii + 1) % 25 == 0:
            cur_all = sum(results["_all"]) / max(1, len(results["_all"])) * 100
            avg_forget = sum(s["forget_rate"] for s in forget_stats) / max(1, len(forget_stats)) * 100
            print(f"  [{ii+1}/{len(data)}] running F1={cur_all:.2f}  "
                  f"avg_forget_rate={avg_forget:.1f}%", flush=True)
        time.sleep(0.05)

    summary = {"mode": label,
               "use_fixed_formula": use_fixed_formula,
               "n_total": len(data),
               "avg_forget_rate": (sum(s["forget_rate"] for s in forget_stats)
                                   / max(1, len(forget_stats))),
               "results": {k: {"n": len(v), "f1": sum(v) / len(v) if v else 0.0}
                           for k, v in results.items()},
               }
    print(f"\n  [{label}] Final:", flush=True)
    for k in ["_all", "knowledge-update", "temporal-reasoning", "multi-session",
              "single-session-user", "single-session-assistant",
              "single-session-preference"]:
        if k in results and results[k]:
            n = len(results[k])
            f1 = sum(results[k]) / n * 100
            print(f"    {k:<27} n={n:>4}  F1={f1:.2f}%", flush=True)
    print(f"    Avg forget rate: {summary['avg_forget_rate']*100:.1f}%", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["official", "fixed", "both"], default="both")
    ap.add_argument("--subset", choices=["all", "ku"], default="all",
                    help="'ku' = knowledge-update only (78 qs); 'all' = full 500")
    args = ap.parse_args()

    print(f"Loading LongMemEval: {LME_PATH}", flush=True)
    data = json.load(open(LME_PATH))
    if args.subset == "ku":
        data = [d for d in data if d.get("question_type") == "knowledge-update"]
    print(f"  {len(data)} items (subset={args.subset})", flush=True)

    summaries = {}
    if args.mode in ("official", "both"):
        summaries["official_buggy"] = run_mode(data, use_fixed_formula=False,
                                               label="official_buggy")
    if args.mode in ("fixed", "both"):
        summaries["official_fixed"] = run_mode(data, use_fixed_formula=True,
                                               label="official_fixed")

    final = {"model": MODEL, "subset": args.subset,
             "data_path": LME_PATH, "summaries": summaries}
    json.dump(final, open(OUT_JSON, "w"), indent=2, ensure_ascii=False)
    print(f"\nSaved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
