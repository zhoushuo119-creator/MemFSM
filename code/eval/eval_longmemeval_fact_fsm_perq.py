#!/usr/bin/env python3
"""
eval_longmemeval_fact_fsm.py — LongMemEval + Fact Extraction + FSM

关键改进: 把对话轮次拆成独立 fact, 再做冲突检测 + 时效评估。
之前 turn-level 122K units 只检测到 55 冲突, 因为整段对话 cosine 太低。
Fact-level 让 "pre-approved $350K" vs "pre-approved $400K" 直接高 cosine 命中。

4 configs:
  A: raw turn baseline (纯 embedding on whole turns)
  B: fact-level baseline (fact extraction + 纯 embedding)
  C: fact + two-stage (fact extraction + conflict detection)
  D: fact + full FSM (fact extraction + conflict detection + TNR + router)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from collections import defaultdict
import numpy as np

SCRIPT_DIR = Path(__file__).parent

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

TOP_K = 5
COSINE_COARSE = 0.70
TNR_ALPHA = 0.3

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

from openai import OpenAI
llm = OpenAI(api_key=API_KEY, base_url=API_BASE)

# ─── Caches ──────────────────────────────────────────────────────────────

FACT_CACHE_PATH = Path(f"{_REPO}/cache/lme_fact_cache.json")
FACT_CACHE = json.loads(FACT_CACHE_PATH.read_text()) if FACT_CACHE_PATH.exists() else {}

CONFLICT_CACHE_PATH = Path(f"{_REPO}/cache/lme_fact_conflict_cache.json")
CONFLICT_CACHE = json.loads(CONFLICT_CACHE_PATH.read_text()) if CONFLICT_CACHE_PATH.exists() else {}

HALFLIFE_CACHE_PATH = Path(f"{_REPO}/cache/lme_fact_halflife_cache.json")
HALFLIFE_CACHE = json.loads(HALFLIFE_CACHE_PATH.read_text()) if HALFLIFE_CACHE_PATH.exists() else {}

ROUTER_CACHE_PATH = Path(f"{_REPO}/cache/lme_fact_router_cache.json")
ROUTER_CACHE = json.loads(ROUTER_CACHE_PATH.read_text()) if ROUTER_CACHE_PATH.exists() else {}


def save_caches():
    FACT_CACHE_PATH.write_text(json.dumps(FACT_CACHE, ensure_ascii=False))
    CONFLICT_CACHE_PATH.write_text(json.dumps(CONFLICT_CACHE, ensure_ascii=False))
    HALFLIFE_CACHE_PATH.write_text(json.dumps(HALFLIFE_CACHE, ensure_ascii=False))
    ROUTER_CACHE_PATH.write_text(json.dumps(ROUTER_CACHE, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════
# Fact Extraction
# ═══════════════════════════════════════════════════════════════════

FACT_PROMPT = """Extract the key personal facts from this conversation turn.
Rules:
- Only extract CONCRETE facts: names, numbers, dates, locations, preferences, events, achievements
- Each fact should be ONE short sentence (under 30 words)
- Do NOT include questions, requests for advice, or general chat
- If no concrete facts, output "NONE"
- Output one fact per line, no numbering

Turn: "{text}"

Facts:"""


def extract_facts(text):
    key = text[:300]
    if key in FACT_CACHE:
        return FACT_CACHE[key]

    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=200, temperature=0.0,
            messages=[{"role": "user", "content": FACT_PROMPT.format(text=text[:500])}],
        )
        raw = resp.choices[0].message.content.strip()
        if "NONE" in raw.upper() and len(raw) < 20:
            facts = []
        else:
            facts = [line.strip() for line in raw.split("\n")
                     if line.strip() and len(line.strip()) > 10
                     and not line.strip().startswith("NONE")]
    except Exception:
        facts = []

    FACT_CACHE[key] = facts
    if len(FACT_CACHE) % 100 == 0:
        FACT_CACHE_PATH.write_text(json.dumps(FACT_CACHE, ensure_ascii=False))
    return facts


# ═══════════════════════════════════════════════════════════════════
# Two-stage Conflict Detection
# ═══════════════════════════════════════════════════════════════════

def llm_check_conflict(a, b):
    key = f"{a[:150]}|||{b[:150]}"
    rev = f"{b[:150]}|||{a[:150]}"
    if key in CONFLICT_CACHE:
        return CONFLICT_CACHE[key]
    if rev in CONFLICT_CACHE:
        return CONFLICT_CACHE[rev]
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=5, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Do these two facts contradict each other (same subject, different values)?\n"
                f"A: {a}\nB: {b}\nAnswer YES or NO:"}])
        is_c = "YES" in resp.choices[0].message.content.strip().upper()
    except Exception:
        is_c = False
    CONFLICT_CACHE[key] = is_c
    return is_c


# ═══════════════════════════════════════════════════════════════════
# Temporal Assessment + TNR
# ═══════════════════════════════════════════════════════════════════

HALFLIFE_PROMPT = """Estimate how long this information remains valid:
Information: "{text}"
Choose: HOURS, DAYS, WEEKS, MONTHS, or YEARS
Answer ONE word:"""

HALFLIFE_MAP = {"HOURS": 1, "DAYS": 3, "WEEKS": 14, "MONTHS": 90, "YEARS": 365}


def get_halflife(text):
    key = text[:200]
    if key in HALFLIFE_CACHE:
        return HALFLIFE_CACHE[key]
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=10, temperature=0.0,
            messages=[{"role": "user", "content": HALFLIFE_PROMPT.format(text=text)}])
        answer = resp.choices[0].message.content.strip().upper()
        for k, v in HALFLIFE_MAP.items():
            if k in answer:
                HALFLIFE_CACHE[key] = v
                return v
    except Exception:
        pass
    HALFLIFE_CACHE[key] = 90
    return 90


def tnr_penalty(age_days, halflife):
    ratio = age_days / max(halflife, 1)
    if ratio <= 1.0:
        return 1.0
    return 1.0 / (1.0 + (ratio - 1.0) * TNR_ALPHA)


# ═══════════════════════════════════════════════════════════════════
# Query Router (v2 conservative)
# ═══════════════════════════════════════════════════════════════════

ROUTER_PROMPT = """Classify this question:
- CURRENT_STATE: Asks about what is TRUE NOW. DEFAULT if unsure.
- HISTORICAL: EXPLICITLY asks about a PAST STATE, what USED TO BE true.
Output ONLY: CURRENT_STATE or HISTORICAL
Question: "{question}"
Category:"""

HISTORICAL_KW = ["used to", "previously", "before the change", "before switching",
    "originally was", "formerly", "what was", "in the past", "the old"]


def classify_query(question):
    key = question.strip()[:200]
    if key in ROUTER_CACHE:
        return ROUTER_CACHE[key]
    q_lower = question.lower()
    for kw in HISTORICAL_KW:
        if kw in q_lower:
            ROUTER_CACHE[key] = "HISTORICAL"
            return "HISTORICAL"
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=10, temperature=0.0,
            messages=[{"role": "user", "content": ROUTER_PROMPT.format(question=question)}])
        if "HISTORICAL" in resp.choices[0].message.content.strip().upper():
            ROUTER_CACHE[key] = "HISTORICAL"
            return "HISTORICAL"
    except Exception:
        pass
    ROUTER_CACHE[key] = "CURRENT_STATE"
    return "CURRENT_STATE"


# ═══════════════════════════════════════════════════════════════════
# Data Loading
# ═══════════════════════════════════════════════════════════════════

def parse_date(date_str):
    s = re.sub(r"\s*\([^)]*\)\s*", " ", str(date_str)).strip()
    for fmt in ("%Y/%m/%d %H:%M", "%Y-%m-%d %H:%M", "%Y/%m/%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    try:
        return datetime.strptime(str(date_str)[:10], "%Y/%m/%d")
    except Exception:
        return None


def build_raw_units(item):
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    q_date = parse_date(item.get("question_date", ""))
    units = []
    for si, session in enumerate(sessions):
        s_date = parse_date(dates[si]) if si < len(dates) else None
        age = max((q_date - s_date).days, 0) if q_date and s_date else 0
        if not isinstance(session, list):
            continue
        for turn in session:
            if turn.get("role") != "user":
                continue
            text = turn.get("content", "").strip()
            if not text or len(text) < 15:
                continue
            units.append({"text": text, "session_idx": si,
                           "date": dates[si] if si < len(dates) else "", "age_days": age})
    return units


def build_fact_units(item):
    sessions = item.get("haystack_sessions", [])
    dates = item.get("haystack_dates", [])
    q_date = parse_date(item.get("question_date", ""))
    units = []
    for si, session in enumerate(sessions):
        s_date = parse_date(dates[si]) if si < len(dates) else None
        age = max((q_date - s_date).days, 0) if q_date and s_date else 0
        if not isinstance(session, list):
            continue
        for turn in session:
            if turn.get("role") != "user":
                continue
            text = turn.get("content", "").strip()
            if not text or len(text) < 15:
                continue
            facts = extract_facts(text)
            for fact in facts:
                units.append({"text": fact, "session_idx": si,
                               "date": dates[si] if si < len(dates) else "", "age_days": age,
                               "source_turn": text[:100]})
    return units


# ═══════════════════════════════════════════════════════════════════
# Eval
# ═══════════════════════════════════════════════════════════════════

def compute_f1(pred, gt):
    pt = set(pred.lower().strip().split())
    gt_t = set(str(gt).lower().strip().split())
    if not gt_t:
        return 1.0 if not pt else 0.0
    if not pt:
        return 0.0
    c = pt & gt_t
    if not c:
        return 0.0
    p, r = len(c) / len(pt), len(c) / len(gt_t)
    return 2 * p * r / (p + r)


def generate_answer(question, units):
    if not units:
        return "I don't have enough information."
    context = "\n".join(f"- [{u['date']}] {u['text'][:300]}" for u in units)
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Based on these conversation excerpts (with dates), answer concisely.\n"
                f"If information conflicts across dates, prefer the more recent one.\n\n"
                f"Excerpts:\n{context}\n\nQuestion: {question}\nAnswer:"}])
        return resp.choices[0].message.content.strip()
    except Exception:
        return ""


# ═══════════════════════════════════════════════════════════════════
# Retrieval configs
# ═══════════════════════════════════════════════════════════════════

def retrieve_topk(scores, units, top_k):
    idx = np.argsort(-scores)[:top_k]
    return [units[i] for i in idx]


def retrieve_filtered(scores, units, superseded, top_k):
    cands = sorted([(i, scores[i]) for i in range(len(units)) if i not in superseded],
                    key=lambda x: -x[1])
    return [units[i] for i, _ in cands[:top_k]]


def retrieve_full_fsm(scores, units, superseded, halflifes, intent, top_k):
    if intent == "HISTORICAL":
        return retrieve_topk(scores, units, top_k)
    rescored = []
    for i, u in enumerate(units):
        if i in superseded:
            continue
        penalty = tnr_penalty(u["age_days"], halflifes[i])
        rescored.append((i, scores[i] * penalty))
    rescored.sort(key=lambda x: -x[1])
    return [units[i] for i, _ in rescored[:top_k]]


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    data_path = None
    for p in [f"{_REPO}/data/longmemeval/longmemeval_oracle.json",
              f"{_REPO}/data/LongMemEval/data/longmemeval_oracle.json",
              f"{_REPO}/data/LongMemEval/data/longmemeval_s.json",
              "/tmp/longmemeval_oracle.json"]:
        if os.path.exists(p):
            data_path = p
            break
    if not data_path:
        print("LongMemEval data not found!", flush=True)
        return

    print(f"Loading: {data_path}", flush=True)
    with open(data_path) as f:
        data = json.load(f)
    print(f"  {len(data)} items", flush=True)

    from collections import Counter
    type_counts = Counter(d["question_type"] for d in data)
    print(f"  Types: {dict(type_counts)}", flush=True)

    CONFIGS = ["A_raw", "B_fact", "C_fact_ts", "D_fact_fsm"]
    metrics = defaultdict(lambda: {c: [] for c in CONFIGS})
    per_question = []  # {qid, question_type, A_raw, B_fact, C_fact_ts, D_fact_fsm}
    conflict_stats = {"total_facts": 0, "total_conflicts": 0, "items_with_conflict": 0}
    intent_dist = defaultdict(int)

    for qi, item in enumerate(data):
        q_type = item["question_type"]
        question = item["question"]
        answer = item["answer"]

        raw_units = build_raw_units(item)
        if len(raw_units) < 2:
            continue

        raw_embs = embed([u["text"] for u in raw_units])
        q_emb = embed([question])[0]
        raw_scores = np.dot(raw_embs, q_emb)
        ret_a = retrieve_topk(raw_scores, raw_units, TOP_K)
        ans_a = generate_answer(question, ret_a)
        f1_a = compute_f1(ans_a, answer)

        fact_units = build_fact_units(item)
        if len(fact_units) < 2:
            fact_units = raw_units

        fact_embs = embed([u["text"] for u in fact_units])
        fact_scores = np.dot(fact_embs, q_emb)
        conflict_stats["total_facts"] += len(fact_units)

        ret_b = retrieve_topk(fact_scores, fact_units, TOP_K)
        ans_b = generate_answer(question, ret_b)
        f1_b = compute_f1(ans_b, answer)

        superseded = set()
        n = len(fact_units)
        if n >= 2:
            sim = np.dot(fact_embs, fact_embs.T)
            candidates = []
            for i in range(n):
                for j in range(i + 1, n):
                    if fact_units[i]["session_idx"] != fact_units[j]["session_idx"]:
                        if sim[i][j] > COSINE_COARSE and fact_units[i]["text"] != fact_units[j]["text"]:
                            candidates.append((i, j, sim[i][j]))

            for i, j, _ in candidates:
                if llm_check_conflict(fact_units[i]["text"], fact_units[j]["text"]):
                    if fact_units[i]["session_idx"] < fact_units[j]["session_idx"]:
                        superseded.add(i)
                    else:
                        superseded.add(j)
                time.sleep(0.1)

        if superseded:
            conflict_stats["total_conflicts"] += len(superseded)
            conflict_stats["items_with_conflict"] += 1

        ret_c = retrieve_filtered(fact_scores, fact_units, superseded, TOP_K)
        ans_c = generate_answer(question, ret_c)
        f1_c = compute_f1(ans_c, answer)

        halflifes = [get_halflife(u["text"]) for u in fact_units]
        intent = classify_query(question)
        intent_dist[intent] += 1

        ret_d = retrieve_full_fsm(fact_scores, fact_units, superseded, halflifes, intent, TOP_K)
        ans_d = generate_answer(question, ret_d)
        f1_d = compute_f1(ans_d, answer)

        for cfg, f1 in [("A_raw", f1_a), ("B_fact", f1_b), ("C_fact_ts", f1_c), ("D_fact_fsm", f1_d)]:
            for key in ["_all", q_type]:
                metrics[key][cfg].append(f1)

        # Per-question dump for bootstrap
        per_question.append({
            "qid": item.get("question_id", f"q{qi}"),
            "question_type": q_type,
            "A_raw": float(f1_a), "B_fact": float(f1_b),
            "C_fact_ts": float(f1_c), "D_fact_fsm": float(f1_d),
        })

        if (qi + 1) % 10 == 0:
            n_done = len(metrics["_all"]["A_raw"])
            line = f"  [{qi+1}/{len(data)}] n={n_done}"
            for c in CONFIGS:
                line += f" {c}={np.mean(metrics['_all'][c])*100:.2f}"
            line += f" conflicts={conflict_stats['total_conflicts']} items_w_conflict={conflict_stats['items_with_conflict']}"
            print(line, flush=True)

        if (qi + 1) % 20 == 0:
            save_caches()
            # Incremental result save (so crashes don't lose everything)
            partial = {"progress": qi + 1, "conflict_stats": conflict_stats,
                       "intent": dict(intent_dist), "results": {}}
            for key, r in metrics.items():
                n = len(r["A_raw"])
                if n == 0:
                    continue
                partial["results"][key] = {"n": n,
                    **{c: float(np.mean(r[c])) for c in CONFIGS}}
            with open(Path(f"{_REPO}/results/longmemeval/longmemeval_fact_fsm_results.json"), "w") as f:
                json.dump(partial, f, indent=2, ensure_ascii=False)

        time.sleep(0.2)

    save_caches()

    print(f"\n{'='*100}", flush=True)
    print("  LongMemEval + Fact Extraction + FSM Results", flush=True)
    print(f"{'='*100}\n", flush=True)

    print("  Conflict stats:", flush=True)
    print(f"    Total facts extracted: {conflict_stats['total_facts']}", flush=True)
    print(f"    Total conflicts found: {conflict_stats['total_conflicts']}", flush=True)
    print(f"    Items with conflicts:  {conflict_stats['items_with_conflict']}/{len(data)}", flush=True)
    print(f"  Intent: {dict(intent_dist)}\n", flush=True)

    hdr = f"  {'Type':<30} {'N':>4}"
    for c in CONFIGS:
        hdr += f"  {c:>12}"
    hdr += f"  {'ΔD-A':>7}"
    print(hdr, flush=True)
    print(f"  {'─'*95}", flush=True)

    order = ["_all", "knowledge-update", "temporal-reasoning", "multi-session",
             "single-session-user", "single-session-assistant", "single-session-preference"]
    for q_type in order:
        if q_type not in metrics:
            continue
        r = metrics[q_type]
        n = len(r["A_raw"])
        if n == 0:
            continue
        vals = {c: np.mean(r[c]) * 100 for c in CONFIGS}
        label = "Overall" if q_type == "_all" else q_type
        line = f"  {label:<30} {n:>4}"
        for c in CONFIGS:
            line += f"  {vals[c]:>11.2f}%"
        line += f"  {vals['D_fact_fsm']-vals['A_raw']:>+6.2f}"
        print(line, flush=True)

    if "knowledge-update" in metrics:
        r = metrics["knowledge-update"]
        n = len(r["A_raw"])
        improved = sum(1 for a, d in zip(r["A_raw"], r["D_fact_fsm"]) if d > a)
        hurt = sum(1 for a, d in zip(r["A_raw"], r["D_fact_fsm"]) if d < a)
        same = n - improved - hurt
        print(f"\n  knowledge-update case analysis: improved={improved} same={same} hurt={hurt} (n={n})", flush=True)

    output = {
        "conflict_stats": conflict_stats,
        "intent": dict(intent_dist),
        "results": {},
        "per_question": per_question,
    }
    for key, r in metrics.items():
        n = len(r["A_raw"])
        if n == 0:
            continue
        output["results"][key] = {"n": n, **{c: float(np.mean(r[c])) for c in CONFIGS}}

    out_path = Path(f"{_REPO}/results/longmemeval/longmemeval_fact_fsm_perq_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
