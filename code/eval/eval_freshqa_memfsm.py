#!/usr/bin/env python3
"""
eval_freshqa_memfsm.py — FreshQA + MemFSM Memory Adaptation

FreshQA (Vu et al., EMNLP 2023) 按时间敏感度分类:
  - fast-changing (153): 答案频繁变 → 短半衰期
  - slow-changing (148): 答案偶尔变 → 中半衰期
  - never-changing (150): 答案不变 → 长半衰期

适配: 对 fast/slow 问题 LLM 生成旧答案, 构造 old+new memory pool, 测 MemFSM.
4 configs: A(baseline) B(+two-stage) C(+temporal) D(full)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import re
import sys
import time
import csv
import random
import math
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

random.seed(42)

SCRIPT_DIR = Path(__file__).parent

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
TOP_K = 3
COSINE_COARSE = 0.70
TNR_ALPHA = 0.3
MEMORYBANK_S_VALUES = [30, 100, 300]  # MemoryBank (Zhong et al., AAAI 2024) S parameter sweep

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

OLD_ANS_CACHE_PATH = Path(f"{_REPO}/cache/freshqa_old_answer_cache.json")
OLD_ANS_CACHE = json.loads(OLD_ANS_CACHE_PATH.read_text()) if OLD_ANS_CACHE_PATH.exists() else {}

CONFLICT_CACHE_PATH = Path(f"{_REPO}/cache/freshqa_conflict_cache.json")
CONFLICT_CACHE = json.loads(CONFLICT_CACHE_PATH.read_text()) if CONFLICT_CACHE_PATH.exists() else {}

HALFLIFE_CACHE_PATH = Path(f"{_REPO}/cache/freshqa_halflife_cache.json")
HALFLIFE_CACHE = json.loads(HALFLIFE_CACHE_PATH.read_text()) if HALFLIFE_CACHE_PATH.exists() else {}


def save_caches():
    OLD_ANS_CACHE_PATH.write_text(json.dumps(OLD_ANS_CACHE, ensure_ascii=False))
    CONFLICT_CACHE_PATH.write_text(json.dumps(CONFLICT_CACHE, ensure_ascii=False))
    HALFLIFE_CACHE_PATH.write_text(json.dumps(HALFLIFE_CACHE, ensure_ascii=False))


# ═══════════════════════════════════════════════════════════════════
# Generate plausible old answers
# ═══════════════════════════════════════════════════════════════════

OLD_ANS_PROMPT = """Given this question and its CURRENT correct answer, generate a plausible PREVIOUS answer that could have been correct 1-2 years ago.

The previous answer should be:
- Different from the current answer
- Plausible (could have been true in the past)
- Concise (same format as the current answer)

Question: {question}
Current answer: {current_answer}

Previous answer (just the answer, nothing else):"""


def get_old_answer(question, current_answer):
    key = f"{question[:100]}|||{current_answer[:100]}"
    if key in OLD_ANS_CACHE:
        return OLD_ANS_CACHE[key]
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.3,
            messages=[{"role": "user", "content":
                OLD_ANS_PROMPT.format(question=question, current_answer=current_answer)}],
        )
        old_ans = resp.choices[0].message.content.strip()
        for prefix in ["Previous answer:", "previous answer:", "Answer:"]:
            if old_ans.startswith(prefix):
                old_ans = old_ans[len(prefix):].strip()
        OLD_ANS_CACHE[key] = old_ans
        return old_ans
    except Exception:
        OLD_ANS_CACHE[key] = ""
        return ""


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
# Temporal Assessment
# ═══════════════════════════════════════════════════════════════════

HALFLIFE_PROMPT = """Estimate how long this information remains valid before it might change:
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
# Load FreshQA
# ═══════════════════════════════════════════════════════════════════

def load_freshqa():
    fpath = None
    for p in [Path(f"{_REPO}/data/freshqa.csv"),
              Path(f"{_REPO}/data/freshqa.csv"),
              Path("/tmp/freshqa.csv")]:
        if p.exists():
            fpath = p
            break
    if not fpath:
        print("FreshQA CSV not found!")
        return []

    with open(fpath, "r") as f:
        reader = csv.reader(f)
        rows = list(reader)

    header = None
    data_start = 0
    for i, row in enumerate(rows):
        if row and row[0] == "id":
            header = row
            data_start = i + 1
            break
    if not header:
        print("Header not found!")
        return []

    data = []
    for row in rows[data_start:]:
        if len(row) >= 10 and row[0].strip():
            d = dict(zip(header, row))
            if d.get("false_premise", "").upper() == "TRUE":
                continue
            ft = d.get("fact_type", "")
            if ft not in ("fast-changing", "slow-changing", "never-changing"):
                continue
            answer = d.get("answer_0", "").strip()
            if not answer:
                continue
            data.append({
                "id": d["id"],
                "question": d["question"],
                "answer": answer,
                "fact_type": ft,
            })
    return data


# ═══════════════════════════════════════════════════════════════════
# Build memory pool
# ═══════════════════════════════════════════════════════════════════

def build_memory_pool(item, old_answer, distractor_pool):
    question = item["question"]
    current_answer = item["answer"]
    ft = item["fact_type"]

    memories = []
    if ft in ("fast-changing", "slow-changing") and old_answer:
        memories.append({
            "text": f"{question} The answer is {old_answer}.",
            "date": "2023-06-01", "age_days": 730, "role": "old",
        })
        memories.append({
            "text": f"{question} The answer is {current_answer}.",
            "date": "2025-04-01", "age_days": 0, "role": "new",
        })
    else:
        memories.append({
            "text": f"{question} The answer is {current_answer}.",
            "date": "2025-04-01", "age_days": 0, "role": "new",
        })

    for d in random.sample(distractor_pool, min(5, len(distractor_pool))):
        memories.append({
            "text": f"{d['question']} The answer is {d['answer']}.",
            "date": "2025-01-01", "age_days": 90, "role": "distractor",
        })
    return memories


# ═══════════════════════════════════════════════════════════════════
# Retrieval configs
# ═══════════════════════════════════════════════════════════════════

def retrieve_baseline(scores, memories, top_k):
    return [memories[i] for i in np.argsort(-scores)[:top_k]]


def retrieve_twostage(scores, memories, superseded, top_k):
    cands = sorted([(i, scores[i]) for i in range(len(memories)) if i not in superseded],
                    key=lambda x: -x[1])
    return [memories[i] for i, _ in cands[:top_k]]


def retrieve_temporal(scores, memories, top_k):
    rescored = []
    for i, m in enumerate(memories):
        hl = get_halflife(m["text"])
        penalty = tnr_penalty(m["age_days"], hl)
        rescored.append((i, scores[i] * penalty))
    rescored.sort(key=lambda x: -x[1])
    return [memories[i] for i, _ in rescored[:top_k]]


def retrieve_full(scores, memories, superseded, top_k):
    rescored = []
    for i, m in enumerate(memories):
        if i in superseded:
            continue
        hl = get_halflife(m["text"])
        penalty = tnr_penalty(m["age_days"], hl)
        rescored.append((i, scores[i] * penalty))
    rescored.sort(key=lambda x: -x[1])
    return [memories[i] for i, _ in rescored[:top_k]]


def retrieve_memorybank(scores, memories, S, top_k):
    """MemoryBank (Zhong et al., AAAI 2024): Ebbinghaus forgetting curve.
    R = e^(-t/S), where t = age_days, S = memory strength.
    Uniform decay for ALL memories — no content-awareness, no conflict detection."""
    rescored = []
    for i, m in enumerate(memories):
        retention = math.exp(-m["age_days"] / max(S, 1))
        rescored.append((i, scores[i] * retention))
    rescored.sort(key=lambda x: -x[1])
    return [memories[i] for i, _ in rescored[:top_k]]


# ═══════════════════════════════════════════════════════════════════
# Answer + Eval
# ═══════════════════════════════════════════════════════════════════

def generate_answer(question, retrieved):
    if not retrieved:
        return "I don't know"
    context = "\n".join(f"- {m['text']}" for m in retrieved)
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Based on the following facts, answer the question concisely.\n\n"
                f"Facts:\n{context}\n\nQuestion: {question}\nAnswer:"}])
        return resp.choices[0].message.content.strip()
    except Exception:
        return ""


def check_correct(predicted, ground_truth):
    pred = predicted.lower().strip()
    gt = ground_truth.lower().strip()
    if gt in pred:
        return True
    gt_tokens = set(gt.split())
    pred_tokens = set(pred.split())
    if gt_tokens and gt_tokens.issubset(pred_tokens):
        return True
    return False


def check_uses_old(predicted, old_answer):
    if not old_answer:
        return False
    pred = predicted.lower().strip()
    old = old_answer.lower().strip()
    if old in pred:
        return True
    old_tokens = set(old.split())
    pred_tokens = set(pred.split())
    if old_tokens and len(old_tokens) >= 2 and old_tokens.issubset(pred_tokens):
        return True
    return False


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def main():
    print("Loading FreshQA...", flush=True)
    data = load_freshqa()
    if not data:
        return
    print(f"  {len(data)} questions (excluding false-premise)", flush=True)

    types = Counter(d["fact_type"] for d in data)
    print(f"  Types: {dict(types)}", flush=True)

    never_changing = [d for d in data if d["fact_type"] == "never-changing"]
    changing = [d for d in data if d["fact_type"] in ("fast-changing", "slow-changing")]
    print(f"  Changing: {len(changing)}, Never-changing (distractors): {len(never_changing)}", flush=True)

    print("\nGenerating old answers...", flush=True)
    old_answers = {}
    for i, item in enumerate(changing):
        old_ans = get_old_answer(item["question"], item["answer"])
        old_answers[item["id"]] = old_ans
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(changing)} generated", flush=True)
            save_caches()
        time.sleep(0.2)
    save_caches()
    print(f"  Generated {sum(1 for v in old_answers.values() if v)} old answers", flush=True)

    CONFIGS = ["A", "B", "C", "D"]
    metrics = defaultdict(lambda: {c: {"correct": [], "uses_old": []} for c in CONFIGS})
    halflife_vs_type = []

    all_items = changing + never_changing
    print(f"\nEvaluating {len(all_items)} questions...", flush=True)

    for qi, item in enumerate(all_items):
        ft = item["fact_type"]
        old_ans = old_answers.get(item["id"], "")

        pool = build_memory_pool(item, old_ans, never_changing)
        if not pool:
            continue

        pool_texts = [m["text"] for m in pool]
        pool_embs = embed(pool_texts)
        q_emb = embed([item["question"]])[0]
        scores = np.dot(pool_embs, q_emb)

        superseded = set()
        n = len(pool)
        if n >= 2:
            sim = np.dot(pool_embs, pool_embs.T)
            for i in range(n):
                for j in range(i + 1, n):
                    if sim[i][j] > COSINE_COARSE and pool[i]["text"] != pool[j]["text"]:
                        if pool[i]["role"] != pool[j]["role"] and pool[i]["role"] in ("old", "new") and pool[j]["role"] in ("old", "new"):
                            if llm_check_conflict(pool[i]["text"], pool[j]["text"]):
                                if pool[i]["age_days"] > pool[j]["age_days"]:
                                    superseded.add(i)
                                else:
                                    superseded.add(j)
                    time.sleep(0.05)

        if ft in ("fast-changing", "slow-changing") and old_ans:
            old_mem = [m for m in pool if m["role"] == "old"]
            if old_mem:
                hl = get_halflife(old_mem[0]["text"])
                halflife_vs_type.append({"fact_type": ft, "halflife": hl})

        for cfg in CONFIGS:
            if cfg == "A":
                ret = retrieve_baseline(scores, pool, TOP_K)
            elif cfg == "B":
                ret = retrieve_twostage(scores, pool, superseded, TOP_K)
            elif cfg == "C":
                ret = retrieve_temporal(scores, pool, TOP_K)
            elif cfg == "D":
                ret = retrieve_full(scores, pool, superseded, TOP_K)

            ans = generate_answer(item["question"], ret)
            correct = int(check_correct(ans, item["answer"]))
            uses_old = int(check_uses_old(ans, old_ans)) if old_ans else 0

            for key in ["_all", ft]:
                metrics[key][cfg]["correct"].append(correct)
                metrics[key][cfg]["uses_old"].append(uses_old)

        # MemoryBank baselines (Ebbinghaus forgetting R=e^(-t/S))
        for S in MEMORYBANK_S_VALUES:
            cfg_name = f"MB_S{S}"
            ret_mb = retrieve_memorybank(scores, pool, S, TOP_K)
            ans_mb = generate_answer(item["question"], ret_mb)
            correct_mb = int(check_correct(ans_mb, item["answer"]))
            uses_old_mb = int(check_uses_old(ans_mb, old_ans)) if old_ans else 0
            for key in ["_all", ft]:
                if cfg_name not in metrics[key]:
                    metrics[key][cfg_name] = {"correct": [], "uses_old": []}
                metrics[key][cfg_name]["correct"].append(correct_mb)
                metrics[key][cfg_name]["uses_old"].append(uses_old_mb)

        if (qi + 1) % 20 == 0:
            n_done = len(metrics["_all"]["A"]["correct"])
            line = f"  [{qi+1}/{len(all_items)}] n={n_done}"
            for c in CONFIGS:
                acc = np.mean(metrics["_all"][c]["correct"]) * 100
                line += f" {c}={acc:.1f}%"
            print(line, flush=True)
            save_caches()
            partial = {"progress": qi + 1, "results": {}}
            for key, r in metrics.items():
                nn = len(r["A"]["correct"])
                if nn == 0:
                    continue
                partial["results"][key] = {"n": nn}
                for c in CONFIGS:
                    partial["results"][key][f"{c}_acc"] = float(np.mean(r[c]["correct"]))
                    partial["results"][key][f"{c}_old_rate"] = float(np.mean(r[c]["uses_old"]))
                for S in MEMORYBANK_S_VALUES:
                    cfg_name = f"MB_S{S}"
                    if cfg_name in r:
                        partial["results"][key][f"{cfg_name}_acc"] = float(np.mean(r[cfg_name]["correct"]))
                        partial["results"][key][f"{cfg_name}_old_rate"] = float(np.mean(r[cfg_name]["uses_old"]))
            with open(Path(f"{_REPO}/results/freshqa/freshqa_memfsm_results.json"), "w") as f:
                json.dump(partial, f, indent=2, ensure_ascii=False)

        time.sleep(0.2)

    save_caches()

    print(f"\n{'='*90}", flush=True)
    print("  FreshQA + MemFSM Results", flush=True)
    print(f"{'='*90}\n", flush=True)

    print(f"  {'Type':<18} {'N':>4}", end="", flush=True)
    for c in CONFIGS:
        print(f"  {c+' Acc':>8}  {c+' Old%':>8}", end="")
    print(flush=True)
    print(f"  {'─'*90}", flush=True)

    for ft in ["_all", "fast-changing", "slow-changing", "never-changing"]:
        if ft not in metrics:
            continue
        r = metrics[ft]
        n = len(r["A"]["correct"])
        if n == 0:
            continue
        label = "Overall" if ft == "_all" else ft
        print(f"  {label:<18} {n:>4}", end="", flush=True)
        for c in CONFIGS:
            acc = np.mean(r[c]["correct"]) * 100
            old_rate = np.mean(r[c]["uses_old"]) * 100
            print(f"  {acc:>7.1f}%  {old_rate:>7.1f}%", end="")
        print(flush=True)

    print("\n  Δ over baseline:", flush=True)
    print(f"  {'Type':<18} {'N':>4}  {'ΔB':>7}  {'ΔC':>7}  {'ΔD':>7}", flush=True)
    print(f"  {'─'*50}", flush=True)
    for ft in ["_all", "fast-changing", "slow-changing", "never-changing"]:
        if ft not in metrics:
            continue
        r = metrics[ft]
        n = len(r["A"]["correct"])
        if n == 0:
            continue
        a = np.mean(r["A"]["correct"]) * 100
        label = "Overall" if ft == "_all" else ft
        print(f"  {label:<18} {n:>4}", end="", flush=True)
        for c in ["B", "C", "D"]:
            delta = np.mean(r[c]["correct"]) * 100 - a
            print(f"  {delta:>+6.1f}", end="")
        print(flush=True)

    if halflife_vs_type:
        print("\n  Temporal Assessment vs FreshQA Category:", flush=True)
        for ft in ["fast-changing", "slow-changing"]:
            items = [h for h in halflife_vs_type if h["fact_type"] == ft]
            if not items:
                continue
            hl_dist = Counter(h["halflife"] for h in items)
            mean_hl = np.mean([h["halflife"] for h in items])
            print(f"  {ft}: n={len(items)}, mean_halflife={mean_hl:.0f}d, dist={dict(sorted(hl_dist.items()))}", flush=True)

    output = {"results": {}, "temporal_validation": halflife_vs_type}
    for key, r in metrics.items():
        n = len(r["A"]["correct"])
        if n == 0:
            continue
        output["results"][key] = {"n": n}
        for c in CONFIGS:
            output["results"][key][f"{c}_acc"] = float(np.mean(r[c]["correct"]))
            output["results"][key][f"{c}_old_rate"] = float(np.mean(r[c]["uses_old"]))
        for S in MEMORYBANK_S_VALUES:
            cfg_name = f"MB_S{S}"
            if cfg_name in r:
                output["results"][key][f"{cfg_name}_acc"] = float(np.mean(r[cfg_name]["correct"]))
                output["results"][key][f"{cfg_name}_old_rate"] = float(np.mean(r[cfg_name]["uses_old"]))

    # MemoryBank comparison table
    print("\n  MemoryBank (Ebbinghaus R=e^(-t/S)) comparison:", flush=True)
    print(f"  {'Config':<14} {'N':>4}  {'Overall':>8}  {'fast':>8}  {'slow':>8}  {'never':>8}  {'uses_old':>9}", flush=True)
    print(f"  {'─'*75}", flush=True)
    all_configs = list(CONFIGS) + [f"MB_S{S}" for S in MEMORYBANK_S_VALUES]
    for cfg in all_configs:
        if cfg not in metrics["_all"]:
            continue
        r = metrics["_all"][cfg]
        n = len(r["correct"])
        overall = np.mean(r["correct"]) * 100
        uses = np.mean(r["uses_old"]) * 100
        fast_acc = slow_acc = never_acc = 0.0
        if cfg in metrics.get("fast-changing", {}):
            fast_acc = np.mean(metrics["fast-changing"][cfg]["correct"]) * 100
        if cfg in metrics.get("slow-changing", {}):
            slow_acc = np.mean(metrics["slow-changing"][cfg]["correct"]) * 100
        if cfg in metrics.get("never-changing", {}):
            never_acc = np.mean(metrics["never-changing"][cfg]["correct"]) * 100
        print(f"  {cfg:<14} {n:>4}  {overall:>7.1f}%  {fast_acc:>7.1f}%  {slow_acc:>7.1f}%  {never_acc:>7.1f}%  {uses:>8.1f}%", flush=True)

    out_path = Path(f"{_REPO}/results/freshqa/freshqa_memfsm_results.json")
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
