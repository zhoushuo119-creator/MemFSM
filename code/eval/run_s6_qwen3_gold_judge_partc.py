#!/usr/bin/env python3
"""
S1 Qwen3 Gold+Judge Part C — robustness check using Qwen3 as a 4th independent
gold-answer source AND judge for Part C only (n=100).

Pipeline per case:
  1. Show case query + ground-truth memories to Qwen3 → get "expected" answer.
  2. Compare Config D's predicted answer against Qwen3's expected via Qwen3 judge.
  3. Aggregate accuracy. Compare with original-gold accuracy on same Part C.

Why: existing S1 multi-source uses sonnet/gpt4o/gemini (Western big labs).
Qwen3 is Chinese / different training; if D's accuracy holds under Qwen3 gold,
the Part C result is not Western-LLM-bias-dependent.

Inputs:
  data/validmem/validmem.json  (queries + expected + memories)
  results/validmem/validmem_eval_v1_1_per_case.json  (Config D predictions)

Output:
  results/validmem/s6_qwen3_gold_judge_partc.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import re
import sys
import time
import requests
from pathlib import Path

OUT = Path(f"{_REPO}/results/validmem/s6_qwen3_gold_judge_partc.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

QWEN_API_KEY = os.environ.get("QWEN_API_KEY", "")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen3-32b")
QWEN_URL = "https://api.openai.com/v1/chat/completions"

MB_PATH = Path(f"{_REPO}/data/validmem/validmem.json")
PER_CASE_PATH = Path(f"{_REPO}/results/validmem/validmem_eval_v1_1_per_case.json")


def qwen_call(messages, max_tokens=80, retries=3):
    """Call Qwen3 with /no_think to skip reasoning tokens."""
    msgs = list(messages)
    if msgs and msgs[-1]["role"] == "user":
        msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + " /no_think"}
    payload = {"model": QWEN_MODEL, "messages": msgs,
               "max_tokens": max_tokens, "temperature": 0.0}
    headers = {"Authorization": f"Bearer {QWEN_API_KEY}", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            r = requests.post(QWEN_URL, headers=headers, json=payload, timeout=60)
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                return (msg.get("content") or msg.get("reasoning_content") or "").strip()
            if attempt == retries - 1:
                return f"<HTTP {r.status_code}>"
            time.sleep(2 ** attempt)
        except Exception as e:
            if attempt == retries - 1:
                return f"<exc: {e}>"
            time.sleep(2 ** attempt)
    return ""


def main():
    print("Loading data...", flush=True)
    mb = json.load(open(MB_PATH))
    cases_by_id = {c["id"]: c for c in mb["cases"]}
    mems_by_id = {m["mem_id"]: m for m in mb["memories"]}
    per_case = json.load(open(PER_CASE_PATH))["per_case"]

    part_c = [c for c in per_case if c["part"] == "C"]
    print(f"  Part C cases: {len(part_c)}", flush=True)

    results = []
    n_correct_qwen = 0
    n_correct_orig = 0
    n_total = 0

    for i, c in enumerate(part_c):
        cid = c["id"]
        case = cases_by_id.get(cid)
        if not case:
            continue
        query = case["query"]
        cd = case.get("current_day", 0)
        gt_mems = [mems_by_id[mid] for mid in case.get("ground_truth", []) if mid in mems_by_id]

        # 1. Qwen3 generates gold answer from GT memories
        ctx = "\n".join(f"- [day {m['created_day']}] {m['description']}"
                        for m in gt_mems)
        gold_msg = [
            {"role": "system", "content": "你是一个简洁的中文助手。基于给定记忆回答问题，只输出关键答案，不要解释。"},
            {"role": "user",
             "content": f"当前: day {cd}\n记忆:\n{ctx}\n\n问题: {query}\n答案（一句话）:"}
        ]
        qwen_gold = qwen_call(gold_msg, max_tokens=60)

        # 2. Qwen3 judges D's prediction vs its gold
        d_pred = c.get("configs", {}).get("D", {}).get("answer", "")
        orig_correct = bool(c.get("configs", {}).get("D", {}).get("correct", False))
        judge_msg = [
            {"role": "user",
             "content": (f"问题: {query}\n"
                         f"标准答案: {qwen_gold}\n"
                         f"待评估答案: {d_pred}\n"
                         f"两个答案语义相同吗？只输出 YES 或 NO:")}
        ]
        judge = qwen_call(judge_msg, max_tokens=5)
        qwen_correct = "YES" in judge.upper()

        results.append({
            "id": cid, "subcategory": c.get("subcategory", ""),
            "query": query, "qwen3_gold": qwen_gold,
            "d_pred": d_pred, "orig_correct": orig_correct,
            "qwen3_judge": judge, "qwen3_correct": qwen_correct,
        })
        n_correct_qwen += int(qwen_correct)
        n_correct_orig += int(orig_correct)
        n_total += 1

        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(part_c)}] qwen_acc={n_correct_qwen/n_total*100:.1f}% "
                  f"orig_acc={n_correct_orig/n_total*100:.1f}%", flush=True)

    summary = {
        "description": "S6 / S1-Qwen3 Gold+Judge Part C robustness check",
        "n": n_total,
        "qwen3_acc_pct": n_correct_qwen / n_total * 100 if n_total else 0,
        "original_gold_acc_pct": n_correct_orig / n_total * 100 if n_total else 0,
        "agreement_pct": sum(int(r["orig_correct"] == r["qwen3_correct"])
                              for r in results) / n_total * 100 if n_total else 0,
        "qwen3_model": QWEN_MODEL,
        "results": results,
    }
    json.dump(summary, open(OUT, "w"), ensure_ascii=False, indent=2)
    print(f"\n  Saved to {OUT}", flush=True)
    print(f"  Qwen3 gold acc: {summary['qwen3_acc_pct']:.1f}%  "
          f"Original gold acc: {summary['original_gold_acc_pct']:.1f}%  "
          f"Agreement: {summary['agreement_pct']:.1f}%", flush=True)


if __name__ == "__main__":
    main()
