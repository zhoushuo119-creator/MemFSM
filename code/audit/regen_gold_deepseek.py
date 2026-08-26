#!/usr/bin/env python3
"""
regen_gold_deepseek.py — Generate ValidMem gold answers from DeepSeek-V3 alone.

For each of 466 cases, prompt DeepSeek-V3 with the query + ground-truth
memory descriptions, and elicit the expected answer. This is the 4th
independent gold-source family (vendor-disjoint from the existing
sonnet/gpt4o/gemini consensus already in s1_multisource_answers.json).

Output:
    local_run/deepseek_gold/gold_deepseek.json
    local_run/deepseek_gold/gold_deepseek_cache.json (resumable)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
import os
import sys
import time
import requests
import threading
import concurrent.futures as cf
from pathlib import Path

REPO = Path(f"{_REPO}")
DATA = json.load(open(REPO / "data/validmem/validmem.json"))
OUT_DIR = REPO / "local_run/deepseek_gold"
OUT_DIR.mkdir(parents=True, exist_ok=True)

JUDGE_KEY = os.environ.get("JUDGE_API_KEY", "")
JUDGE_MODEL_ID = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
JUDGE_URL = os.environ.get("OPUS_BASE_URL", "https://api.anthropic.com/v1/messages")

CACHE_FILE = OUT_DIR / "gold_deepseek_cache.json"
OUT_FILE = OUT_DIR / "gold_deepseek.json"

cache = {}
if CACHE_FILE.exists():
    cache = json.load(open(CACHE_FILE))
print(f"[regen] cache start: {len(cache)} entries", flush=True)
cache_lock = threading.Lock()


def call_deepseek(query, memories, current_day):
    ctx = "\n".join(f"- [day {m['created_day']}] {m['description']}" for m in memories) or "(no memories)"
    prompt = (
        f"Current time: day {current_day}\n"
        f"Memories:\n{ctx}\n\n"
        f"Question: {query}\n"
        f"Answer concisely (one phrase). If the relevant info has expired or "
        f"conflicts, say so. Output only the answer, no explanation."
    )
    payload = {"model": JUDGE_MODEL_ID, "max_tokens": 800,
               "messages": [{"role": "user", "content": prompt}]}
    headers = {
        # Bearer for OpenAI-compatible proxies; x-api-key for the public Anthropic API.
        "Authorization": f"Bearer {JUDGE_KEY}",
        "x-api-key": JUDGE_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    for attempt in range(6):
        try:
            r = requests.post(JUDGE_URL, headers=headers, json=payload, timeout=60)
            if r.status_code == 200:
                # DeepSeek-V3 returns thinking + text blocks; use text if present, else last 200c of thinking
                txt = ""
                think = ""
                for b in r.json().get("content", []):
                    if b.get("type") == "text":
                        txt = b.get("text", "").strip()
                    elif b.get("type") == "thinking":
                        think = b.get("thinking", "")
                if txt:
                    return txt
                # Fallback: extract a final-answer-looking line from thinking
                for line in reversed(think.split("\n")):
                    line = line.strip()
                    if line and not line.endswith(":"):
                        return line[:200]
                return ""
            if r.status_code == 429:
                # exponential backoff up to ~32s
                time.sleep(2 ** attempt)
                continue
            if attempt == 5:
                return f"<HTTP_{r.status_code}>"
            time.sleep(2 ** attempt)
        except Exception as e:
            if attempt == 5:
                return f"<EXC_{type(e).__name__}>"
            time.sleep(2 ** attempt)
    return f"<HTTP_429>"


def process(case_mems_tuple):
    case, mems_by_id = case_mems_tuple
    cid = case["id"]
    if cid in cache:
        return cid, cache[cid]
    gt_mems = [mems_by_id[mid] for mid in case.get("ground_truth", []) if mid in mems_by_id]
    ans = call_deepseek(case["query"], gt_mems, case.get("current_day", 0))
    rec = {
        "id": cid,
        "part": case["part"],
        "subcategory": case.get("subcategory", ""),
        "query": case["query"],
        "original_expected": case["expected_answer"],
        "deepseek_gold": ans,
    }
    with cache_lock:
        cache[cid] = rec
    return cid, rec


def main():
    cases = DATA["cases"]
    mems_by_id = {m["mem_id"]: m for m in DATA["memories"]}
    todo = [(c, mems_by_id) for c in cases if c["id"] not in cache]
    print(f"[regen] total={len(cases)}, cached={len(cache)}, todo={len(todo)}",
          flush=True)

    if todo:
        with cf.ThreadPoolExecutor(max_workers=3) as ex:
            futures = [ex.submit(process, t) for t in todo]
            done = 0
            for f in cf.as_completed(futures):
                cid, _rec = f.result()
                done += 1
                if done % 50 == 0:
                    with cache_lock:
                        json.dump(cache, open(CACHE_FILE, "w"), ensure_ascii=False, indent=2)
                    print(f"[regen] {done}/{len(todo)} done", flush=True)

    json.dump(cache, open(CACHE_FILE, "w"), ensure_ascii=False, indent=2)
    # Final structured output
    final = {
        "model": JUDGE_MODEL_ID,
        "n_cases": len(cases),
        "results": [cache[c["id"]] for c in cases if c["id"] in cache],
    }
    json.dump(final, open(OUT_FILE, "w"), ensure_ascii=False, indent=2)
    print(f"[regen] saved: {OUT_FILE} ({len(final['results'])} entries)", flush=True)


if __name__ == "__main__":
    main()
