#!/usr/bin/env python3
"""
eval_locomo_memorybank_port.py — LoCoMo × MemoryBank (AAAI 2024) baseline.

Uses `memorybank_official_port.MemoryBankPipeline` — a bit-for-bit faithful
reimplementation of the official MemoryBank-SiliconFriend retrieval pipeline
(rationale & cited line numbers inside `memorybank_official_port.py`).

Data adapter:
    LoCoMo `observation[session_N_observation][speaker] = [[text, dia_id], ...]`
    → MemoryBank native `{user: {history: {YYYY-MM-DD: [{query, response}]}, summary: ...}}`.
    Each observation item becomes one {query, response} pair, where `response`
    carries the raw observation text and `query` is a stable probe
    ("What does {speaker} know?") so the embedder gets consistent input.

Eval:
    For each LoCoMo conv, build memory_dict → load_and_forget(current_date) →
    iterate 199 questions → search top-6 → GPT-4o-mini answer → F1.

Reports F1 per LoCoMo category (single-hop / temporal / multi-hop /
open-domain / adversarial) matching our other LoCoMo evaluators.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import os
import re
import sys
import json
import time
from pathlib import Path
from datetime import date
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

LOCOMO_PATH = f"{_REPO}/data/locomo10.json"
OUT_JSON = Path(f"{_REPO}/results/locomo/locomo_memorybank_port_results.json")

# ─── Embedder: MiniLM-L6-v2 (matches MemoryBank's EMBEDDING_MODEL_EN) ─────
print("Loading all-MiniLM-L6-v2 (MemoryBank's default English embedder)...", flush=True)
from sentence_transformers import SentenceTransformer  # noqa: E402
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts):
    """Returns L2-normalized [N, D] numpy array."""
    embs = encoder.encode(list(texts), show_progress_bar=False)
    return np.asarray(embs, dtype=np.float32)


print("  OK", flush=True)

# ─── LoCoMo date parsing (same as our other evaluators) ──────────────────
MONTH_MAP = {m: i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December"])}


def parse_session_date(date_str):
    if not date_str:
        return date(2023, 6, 1)
    try:
        m = re.search(r'(\d+)\s+([A-Za-z]+),?\s+(\d{4})', date_str)
        if m:
            return date(int(m.group(3)), MONTH_MAP.get(m.group(2), 6), int(m.group(1)))
    except Exception:
        pass
    return date(2023, 6, 1)


def get_session_dates(conv):
    return {k.replace("_date_time", ""): parse_session_date(v)
            for k, v in conv.items() if k.endswith("_date_time")}


def locomo_to_memorybank(conv, user_label):
    """Convert LoCoMo observation dict → MemoryBank native JSON."""
    session_dates = get_session_dates(conv)
    history = defaultdict(list)
    summary = {}
    for obs_key in sorted(conv.get("observation", {}).keys()):
        sess_num = obs_key.replace("_observation", "")
        sd = session_dates.get(sess_num, date(2023, 6, 1)).isoformat()
        sess_obs = conv["observation"][obs_key]
        if not isinstance(sess_obs, dict):
            continue
        day_lines = []
        for speaker, items in sess_obs.items():
            if not isinstance(items, list):
                continue
            for it in items:
                text = it[0] if isinstance(it, list) else str(it)
                if not text:
                    continue
                history[sd].append({
                    "query": f"What does {speaker} know?",
                    "response": f"{speaker}: {text}",
                })
                day_lines.append(f"{speaker}: {text}")
        if day_lines:
            summary[sd] = " | ".join(day_lines[:5])
    return {user_label: {"history": dict(history), "summary": summary}}


# ─── F1 (identical to eval_locomo_session_recency.py:235-246) ────────────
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


def generate_answer(question, retrieved, current_day_str):
    if not retrieved:
        return ""
    ctx = "\n".join(f"- [{m.date}] {m.text.split(':', 1)[-1].strip()}"
                    for m, _ in retrieved)
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Based on these conversation memories (with dates), answer concisely.\n"
                f"If memories conflict, prefer the more recent one.\n\n"
                f"Memories:\n{ctx}\n\nQuestion: {question}\nAnswer:"}])
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"    LLM error: {e}", flush=True)
        return ""


CAT_MAP = {1: "single-hop", 2: "temporal", 3: "multi-hop",
           4: "open-domain", 5: "adversarial"}


def main():
    print(f"Loading LoCoMo: {LOCOMO_PATH}", flush=True)
    data = json.load(open(LOCOMO_PATH))
    print(f"  {len(data)} conversations", flush=True)

    results = defaultdict(list)
    forget_stats = []

    for ci, conv in enumerate(data):
        sample_id = conv.get("sample_id", f"conv_{ci}")
        user_label = f"locomo_{sample_id}"
        session_dates = get_session_dates(conv)
        cur_dt = max(session_dates.values()) if session_dates else date(2024, 1, 4)
        cur_date_str = cur_dt.isoformat()

        mb_data = locomo_to_memorybank(conv, user_label)
        total_mems = sum(len(v) for v in mb_data[user_label]["history"].values())

        # Run official MemoryBank Ebbinghaus forget + FAISS retrieval
        mb = MemoryBankPipeline(embedder=embed, seed=42, top_k=6)
        mb.load_and_forget(mb_data, cur_date_str)
        kept = mb.n_memories
        dropped = total_mems - kept
        forget_stats.append({"conv": sample_id, "total": total_mems,
                             "kept": kept, "dropped": dropped,
                             "forget_rate": dropped / max(1, total_mems)})

        qa_list = conv.get("qa", [])
        print(f"\nConv {ci} ({sample_id}): cur_date={cur_date_str}  "
              f"memories total={total_mems} kept={kept} "
              f"forget_rate={dropped/max(1,total_mems)*100:.1f}%  "
              f"n_questions={len(qa_list)}", flush=True)

        for qi, qa in enumerate(qa_list):
            q = qa.get("question", "")
            gt = qa.get("answer", "")
            cat = CAT_MAP.get(qa.get("category", 0), "unknown")
            if not q:
                continue
            retrieved = mb.search(q, current_date=cur_date_str, k=6)
            ans = generate_answer(q, retrieved, cur_date_str)
            f1 = compute_f1(ans, gt)
            results[cat].append(f1)
            results["_all"].append(f1)

            if (qi + 1) % 25 == 0:
                cur_all = sum(results["_all"]) / max(1, len(results["_all"])) * 100
                print(f"    [{qi+1}/{len(qa_list)}] running F1 on _all = {cur_all:.2f}",
                      flush=True)
            time.sleep(0.05)

        # Incremental save after each conv
        snap = {"progress_convs": ci + 1,
                "model": MODEL,
                "forget_stats": forget_stats,
                "results": {k: {"n": len(v),
                                "f1": sum(v) / len(v) if v else 0.0}
                            for k, v in results.items()}}
        json.dump(snap, open(OUT_JSON, "w"), indent=2, ensure_ascii=False)
        print(f"  Saved after conv {ci+1}: _all F1 = "
              f"{snap['results']['_all']['f1']*100:.2f}%", flush=True)

    print(f"\n{'='*72}")
    print("  LoCoMo + MemoryBank (Official Port) Results")
    print(f"{'='*72}")
    for k in ["_all", "single-hop", "temporal", "multi-hop", "open-domain", "adversarial"]:
        if k in results and results[k]:
            n = len(results[k])
            f1 = sum(results[k]) / n * 100
            print(f"  {k:<14} n={n:>4}  F1={f1:.2f}%")
    avg_forget = sum(s["forget_rate"] for s in forget_stats) / max(1, len(forget_stats)) * 100
    print(f"\n  Avg Ebbinghaus forget rate: {avg_forget:.1f}% (across {len(forget_stats)} convs)")
    print(f"\nSaved: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
