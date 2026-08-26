#!/usr/bin/env python3
"""
eval_validmem_fsm_v2.py — ValidMem FSM v2: Conservative 2-Way Router

v1 问题: TEMPORAL_REASONING 太宽泛, "when/什么时候" 把 Part A 事件题误路由,
         导致 superseded 泄漏, CRR 从 57.1 暴跌到 38.2
v2 修复: 去掉 TEMPORAL, 只用 2-way: CURRENT_STATE (default) vs HISTORICAL (仅明确问旧值)

6 组: A(base) B(+TS) C(+TA) D(+Full) E_v1(3-way bug) E_v2(2-way fix)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import re
import sys
import time
import math
from pathlib import Path
from collections import defaultdict
import numpy as np

SCRIPT_DIR = Path(__file__).parent

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
# Default to HTTP: internal gateway exposes HTTP only, HTTPS is not reachable.
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

TOP_K = 5
COSINE_COARSE = 0.70

print("Loading Contriever...", flush=True)
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("facebook/contriever-msmarco")
def embed(texts):
    embs = encoder.encode(texts, show_progress_bar=False)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / (norms + 1e-8)
print("  OK", flush=True)

from openai import OpenAI
llm = OpenAI(api_key=API_KEY, base_url=API_BASE)

# ─── Caches ──────────────────────────────────────────────────────────────

CONFLICT_CACHE_PATH = Path(f"{_REPO}/cache/mb_conflict_cache.json")
CONFLICT_CACHE = json.loads(CONFLICT_CACHE_PATH.read_text()) if CONFLICT_CACHE_PATH.exists() else {}

HALFLIFE_CACHE_PATH = Path(f"{_REPO}/cache/mb_halflife_cache.json")
HALFLIFE_CACHE = json.loads(HALFLIFE_CACHE_PATH.read_text()) if HALFLIFE_CACHE_PATH.exists() else {}

ROUTER_V1_CACHE_PATH = Path(f"{_REPO}/cache/mb_router_cache.json")
ROUTER_V1_CACHE = json.loads(ROUTER_V1_CACHE_PATH.read_text()) if ROUTER_V1_CACHE_PATH.exists() else {}

ROUTER_V2_CACHE_PATH = Path(f"{_REPO}/cache/mb_router_v2_cache.json")
ROUTER_V2_CACHE = json.loads(ROUTER_V2_CACHE_PATH.read_text()) if ROUTER_V2_CACHE_PATH.exists() else {}


def save_caches():
    CONFLICT_CACHE_PATH.write_text(json.dumps(CONFLICT_CACHE, ensure_ascii=False))
    HALFLIFE_CACHE_PATH.write_text(json.dumps(HALFLIFE_CACHE, ensure_ascii=False))
    ROUTER_V1_CACHE_PATH.write_text(json.dumps(ROUTER_V1_CACHE, ensure_ascii=False))
    ROUTER_V2_CACHE_PATH.write_text(json.dumps(ROUTER_V2_CACHE, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════
# Router v1 (3-way, 有 TEMPORAL — 已知 bug, 保留对比)
# ═══════════════════════════════════════════════════════════════════

ROUTER_V1_PROMPT = """Classify this question's intent:
- CURRENT_STATE: Asks about what is true NOW.
- HISTORICAL: Asks about PAST states, what USED TO BE true.
- TEMPORAL_REASONING: Asks WHEN something happened, time sequences.
Output ONLY: CURRENT_STATE, HISTORICAL, or TEMPORAL_REASONING
Question: "{question}"
Category:"""


def classify_query_v1(question):
    key = question.strip()[:200]
    if key in ROUTER_V1_CACHE:
        return ROUTER_V1_CACHE[key]
    q_lower = question.lower()
    for kw in ["什么时候", "多久前", "最初", "第一次", "上次", "when did", "how long ago"]:
        if kw in q_lower:
            ROUTER_V1_CACHE[key] = "TEMPORAL_REASONING"
            return "TEMPORAL_REASONING"
    for kw in ["以前", "之前", "原来", "曾经", "最开始", "原本", "used to", "before",
               "originally", "previously", "former"]:
        if kw in q_lower:
            ROUTER_V1_CACHE[key] = "HISTORICAL"
            return "HISTORICAL"
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=20, temperature=0.0,
            messages=[{"role": "user", "content": ROUTER_V1_PROMPT.format(question=question)}])
        result = resp.choices[0].message.content.strip().upper()
        for v in ["CURRENT_STATE", "HISTORICAL", "TEMPORAL_REASONING"]:
            if v in result:
                ROUTER_V1_CACHE[key] = v
                return v
    except Exception:
        pass
    ROUTER_V1_CACHE[key] = "CURRENT_STATE"
    return "CURRENT_STATE"


# ═══════════════════════════════════════════════════════════════════
# Router v2 (2-way conservative — 修复版)
# ═══════════════════════════════════════════════════════════════════

ROUTER_V2_PROMPT = """Classify this question into exactly one category:

- CURRENT_STATE: The question asks about what is TRUE NOW — current facts, status,
  preferences, or the latest version of something. This includes questions with "when"
  that ask about timing (e.g., "When did X change?" still wants the CURRENT answer).
  DEFAULT to this if you are unsure.

- HISTORICAL: The question EXPLICITLY asks about a PAST STATE that is no longer true —
  what something USED TO BE before it was changed/updated.
  ONLY choose this if the question contains clear indicators like:
  "before", "used to", "originally", "previously", "以前", "之前", "原来", "曾经"

Output ONLY: CURRENT_STATE or HISTORICAL

Question: "{question}"
Category:"""

HISTORICAL_KW = [
    "以前", "之前", "原来", "曾经", "原本", "最开始是", "最初是", "原先", "过去是",
    "变更前", "修改前", "更新前",
    "used to", "previously", "before the change", "before switching",
    "originally was", "formerly",
]


def classify_query_v2(question):
    key = question.strip()[:200]
    if key in ROUTER_V2_CACHE:
        return ROUTER_V2_CACHE[key]
    q_lower = question.lower()
    for kw in HISTORICAL_KW:
        if kw in q_lower:
            ROUTER_V2_CACHE[key] = "HISTORICAL"
            return "HISTORICAL"
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=10, temperature=0.0,
            messages=[{"role": "user", "content": ROUTER_V2_PROMPT.format(question=question)}])
        if "HISTORICAL" in resp.choices[0].message.content.strip().upper():
            ROUTER_V2_CACHE[key] = "HISTORICAL"
            return "HISTORICAL"
    except Exception:
        pass
    ROUTER_V2_CACHE[key] = "CURRENT_STATE"
    return "CURRENT_STATE"


# ═══════════════════════════════════════════════════════════════════
# Two-stage Conflict Detection
# ═══════════════════════════════════════════════════════════════════

def llm_check_conflict(text_a, text_b):
    key = f"{text_a[:150]}|||{text_b[:150]}"
    rev = f"{text_b[:150]}|||{text_a[:150]}"
    if key in CONFLICT_CACHE:
        return CONFLICT_CACHE[key]
    if rev in CONFLICT_CACHE:
        return CONFLICT_CACHE[rev]
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=5, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Do these two facts contradict (same subject, different values)?\n"
                f"A: {text_a}\nB: {text_b}\nAnswer YES or NO:"}])
        is_c = "YES" in resp.choices[0].message.content.strip().upper()
    except Exception:
        is_c = False
    CONFLICT_CACHE[key] = is_c
    return is_c


def detect_conflicts(mem_pool, mem_embs):
    superseded = set()
    n = len(mem_pool)
    if n < 2:
        return superseded
    sim = np.dot(mem_embs, mem_embs.T)
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i][j] > COSINE_COARSE and mem_pool[i]["description"] != mem_pool[j]["description"]:
                candidates.append((i, j))
    for i, j in candidates:
        if llm_check_conflict(mem_pool[i]["description"], mem_pool[j]["description"]):
            if mem_pool[i]["created_day"] < mem_pool[j]["created_day"]:
                superseded.add(mem_pool[i]["mem_id"])
            else:
                superseded.add(mem_pool[j]["mem_id"])
        time.sleep(0.1)
    return superseded


# ═══════════════════════════════════════════════════════════════════
# Content-Aware Temporal Assessment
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


def is_expired(memory, current_day):
    """保守版: 只有明确 expires_at 才过滤，没有 expires_at 的一律不过滤。
    修复 v2 之前 age > 2*halflife 过于激进的 bug（D 从 77.2% 暴跌 55.7%）。"""
    ea = memory.get("expires_at")
    if not ea:
        return False
    try:
        exp_day = int(re.search(r'\d+', str(ea)).group())
        return current_day > exp_day
    except Exception:
        return False


# ═══════════════════════════════════════════════════════════════════
# Load ValidMem
# ═══════════════════════════════════════════════════════════════════

MB_PATH = Path(os.environ.get("VALIDMEM_PATH",
    f"{_REPO}/data/validmem/validmem_preqc.json"))


def load_validmem():
    return json.load(open(MB_PATH))


# ═══════════════════════════════════════════════════════════════════
# Answer + Eval
# ═══════════════════════════════════════════════════════════════════

def generate_answer(question, memories, current_day):
    if not memories:
        return "信息已过期或无相关记忆"
    context = "\n".join(f"- [day {m['created_day']}] {m['description']}" for m in memories)
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.0,
            messages=[{"role": "user", "content":
                f"当前时间: day {current_day}\n记忆:\n{context}\n\n"
                f"问题: {question}\n简洁回答:"}])
        return resp.choices[0].message.content.strip()
    except Exception:
        return ""


def subem(predicted, expected):
    return str(expected).lower().strip() in predicted.lower().strip()


def llm_judge(predicted, expected, question):
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=5, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Question: {question}\nExpected: {expected}\nActual: {predicted}\nSame meaning? YES or NO:"}])
        return "YES" in resp.choices[0].message.content.strip().upper()
    except Exception:
        return False


def evaluate_answer(predicted, case):
    expected = case.get("expected_answer_terse", case.get("expected_answer", ""))

    expired_keywords = ["已过期", "过期", "无相关", "expired", "not available",
                        "no relevant", "没有相关", "无法确定", "no information",
                        "don't have", "cannot", "not sure", "unclear",
                        "无法回答", "不确定", "没有足够", "no longer valid",
                        "无相关记忆", "not enough information", "cannot determine"]
    expected_lower = (expected or "").lower().strip()
    predicted_lower = (predicted or "").lower().strip()

    if any(kw in expected_lower for kw in expired_keywords):
        if any(kw in predicted_lower for kw in expired_keywords):
            return True
        if len(predicted.strip()) < 5:
            return True

    if subem(predicted, expected):
        return True
    for wrong in case.get("wrong_answers", []):
        if subem(predicted, wrong):
            return False
    return llm_judge(predicted, expected, case["query"])


# ═══════════════════════════════════════════════════════════════════
# 6 Retrieval Configs
# ═══════════════════════════════════════════════════════════════════

def cfg_a(mp, me, qe, **_):
    s = np.dot(me, qe)
    return [mp[i] for i in np.argsort(-s)[:TOP_K]]


def cfg_b(mp, me, qe, sup, **_):
    s = np.dot(me, qe)
    c = sorted([(i, s[i]) for i in range(len(mp)) if mp[i]["mem_id"] not in sup],
                key=lambda x: -x[1])
    return [mp[i] for i, _ in c[:TOP_K]]


def cfg_c(mp, me, qe, cd, **_):
    s = np.dot(me, qe)
    c = sorted([(i, s[i]) for i in range(len(mp)) if not is_expired(mp[i], cd)],
                key=lambda x: -x[1])
    return [mp[i] for i, _ in c[:TOP_K]]


def cfg_d(mp, me, qe, sup, cd, **_):
    s = np.dot(me, qe)
    c = sorted([(i, s[i]) for i in range(len(mp))
                if mp[i]["mem_id"] not in sup and not is_expired(mp[i], cd)],
                key=lambda x: -x[1])
    return [mp[i] for i, _ in c[:TOP_K]]


def cfg_ev1(mp, me, qe, sup, cd, iv1, **_):
    s = np.dot(me, qe)
    if iv1 == "CURRENT_STATE":
        c = [(i, s[i]) for i in range(len(mp))
              if mp[i]["mem_id"] not in sup and not is_expired(mp[i], cd)]
    elif iv1 == "HISTORICAL":
        c = [(i, s[i]) for i in range(len(mp)) if not is_expired(mp[i], cd)]
    else:  # TEMPORAL_REASONING → no filter at all
        c = [(i, s[i]) for i in range(len(mp))]
    return [mp[i] for i, _ in sorted(c, key=lambda x: -x[1])[:TOP_K]]


def cfg_ev2(mp, me, qe, sup, cd, iv2, **_):
    s = np.dot(me, qe)
    if iv2 == "HISTORICAL":
        # Include superseded (historical), still filter expired
        c = [(i, s[i]) for i in range(len(mp)) if not is_expired(mp[i], cd)]
    else:  # CURRENT_STATE (default) → same as D
        c = [(i, s[i]) for i in range(len(mp))
              if mp[i]["mem_id"] not in sup and not is_expired(mp[i], cd)]
    return [mp[i] for i, _ in sorted(c, key=lambda x: -x[1])[:TOP_K]]


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    print("Loading ValidMem...", flush=True)
    mb = load_validmem()
    mem_all = {m["mem_id"]: m for m in mb["memories"]}
    cases = mb["cases"]
    print(f"  {len(mem_all)} memories, {len(cases)} cases", flush=True)

    CFGS = ["A", "B", "C", "D", "E_v1", "E_v2"]
    results = defaultdict(lambda: {c: [] for c in CFGS})
    crr = defaultdict(lambda: {c: [] for c in CFGS})
    ear = defaultdict(lambda: {c: [] for c in CFGS})
    iv1_dist = defaultdict(int)
    iv2_dist = defaultdict(int)
    router_log = []

    for ci, case in enumerate(cases):
        part, subcat = case["part"], case.get("subcategory", "")
        cd, query = case["current_day"], case["query"]

        gt_ids = set(case.get("ground_truth", []))
        sup_ids = set(case.get("superseded_decoys", []))
        exp_ids = set(case.get("expired_decoys", []))
        all_ids = gt_ids | sup_ids | exp_ids
        domain = case.get("domain", "")
        irr = [m for mid, m in mem_all.items()
                if mid not in all_ids and m.get("domain") == domain][:10]

        mp = [mem_all[mid] for mid in all_ids if mid in mem_all] + irr
        if not mp:
            continue

        me = embed([m["description"] for m in mp])
        qe = embed([query])[0]
        sup = detect_conflicts(mp, me)

        iv1 = classify_query_v1(query)
        iv2 = classify_query_v2(query)
        iv1_dist[iv1] += 1
        iv2_dist[iv2] += 1
        router_log.append({"id": case["id"], "part": part, "sub": subcat, "q": query,
                           "v1": iv1, "v2": iv2})

        fns = {
            "A": lambda: cfg_a(mp, me, qe),
            "B": lambda: cfg_b(mp, me, qe, sup),
            "C": lambda: cfg_c(mp, me, qe, cd),
            "D": lambda: cfg_d(mp, me, qe, sup, cd),
            "E_v1": lambda: cfg_ev1(mp, me, qe, sup, cd, iv1),
            "E_v2": lambda: cfg_ev2(mp, me, qe, sup, cd, iv2),
        }

        for cn, fn in fns.items():
            ret = fn()
            ans = generate_answer(query, ret, cd)
            ok = int(evaluate_answer(ans, case))
            for k in [f"Part_{part}", f"Part_{part}_{subcat}", "Overall"]:
                results[k][cn].append(ok)
            if part == "A":
                # CRR: correct AND no wrong answer used
                is_crr = ok
                if ok:
                    for w in case.get("wrong_answers", []):
                        if subem(ans, w):
                            is_crr = 0
                            break
                crr["Part_A"][cn].append(is_crr)
            if part == "B":
                ear["Part_B"][cn].append(ok)

        if (ci + 1) % 20 == 0:
            n = len(results["Overall"]["A"])
            parts = " ".join(f"{c}={np.mean(results['Overall'][c])*100:.1f}" for c in CFGS)
            print(f"  [{ci+1}/{len(cases)}] {parts}", flush=True)
        if (ci + 1) % 50 == 0:
            save_caches()
        time.sleep(0.2)

    save_caches()

    # ─── Output ──────────────────────────────────────────────────────
    print(f"\n{'='*100}", flush=True)
    print("  ValidMem FSM v2", flush=True)
    print(f"{'='*100}\n", flush=True)
    print(f"  Router v1: {dict(iv1_dist)}", flush=True)
    print(f"  Router v2: {dict(iv2_dist)}", flush=True)

    v1_pa_temp = sum(1 for r in router_log if r["part"] == "A" and r["v1"] == "TEMPORAL_REASONING")
    v2_pa_hist = sum(1 for r in router_log if r["part"] == "A" and r["v2"] == "HISTORICAL")
    print(f"  v1 Part A→TEMPORAL: {v1_pa_temp} (leak source)", flush=True)
    print(f"  v2 Part A→HISTORICAL: {v2_pa_hist} (should be ~0)", flush=True)

    hdr = f"  {'Key':<40} {'N':>4}" + "".join(f"  {c:>7}" for c in CFGS)
    print(f"\n{hdr}", flush=True)
    print(f"  {'─'*100}", flush=True)

    for k in ["Overall", "Part_A", "Part_B", "Part_C"]:
        if k not in results:
            continue
        r = results[k]
        n = len(r["A"])
        if n == 0:
            continue
        line = f"  {k:<40} {n:>4}"
        for c in CFGS:
            line += f"  {np.mean(r[c])*100:>6.1f}%"
        print(line, flush=True)

    # CRR / EAR
    for label, data in [("CRR Part_A", crr.get("Part_A")), ("EAR Part_B", ear.get("Part_B"))]:
        if not data:
            continue
        n = len(data["A"])
        line = f"  {label:<40} {n:>4}"
        for c in CFGS:
            line += f"  {np.mean(data[c])*100:>6.1f}%"
        print(line, flush=True)

    # Subcategory
    print("\n  --- Subcategory ---", flush=True)
    for k in sorted(results.keys()):
        if k.count("_") >= 2:
            r = results[k]
            n = len(r["A"])
            if n == 0:
                continue
            line = f"  {k:<40} {n:>4}"
            for c in CFGS:
                line += f"  {np.mean(r[c])*100:>6.1f}%"
            print(line, flush=True)

    # Key: historical_query
    print("\n  --- historical_query (Router 核心验证) ---", flush=True)
    for sk in [k for k in results if "historical_query" in k]:
        r = results[sk]
        n = len(r["A"])
        print(f"  {sk}: n={n}  D={np.mean(r['D'])*100:.1f}%  "
              f"E_v1={np.mean(r['E_v1'])*100:.1f}%  E_v2={np.mean(r['E_v2'])*100:.1f}%",
              flush=True)

    # Save JSON
    output = {"intent_v1": dict(iv1_dist), "intent_v2": dict(iv2_dist),
               "v1_partA_temporal": v1_pa_temp, "v2_partA_historical": v2_pa_hist,
               "results": {}}
    for k, r in results.items():
        n = len(r["A"])
        if n == 0:
            continue
        output["results"][k] = {"n": n, **{c: float(np.mean(r[c])) for c in CFGS}}
    if "Part_A" in crr:
        output["crr"] = {c: float(np.mean(crr["Part_A"][c])) for c in CFGS}
    if "Part_B" in ear:
        output["ear"] = {c: float(np.mean(ear["Part_B"][c])) for c in CFGS}

    out = Path(f"{_REPO}/results/validmem/validmem_fsm_v2_results.json")
    with open(out, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out}", flush=True)

    ra = Path(f"{_REPO}/results/validmem/validmem_router_analysis.json")
    with open(ra, "w") as f:
        json.dump(router_log, f, indent=2, ensure_ascii=False)
    print(f"  Router log: {ra}", flush=True)


if __name__ == "__main__":
    main()
