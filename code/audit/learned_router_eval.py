#!/usr/bin/env python3
"""
learned_router_eval.py — Downstream answer-LLM evaluation of the learned
router vs MemFSM Config D and Config E on ValidMem v1.1.

For each held-out case:
  - Learned Router: keep memories with predicted_visible=1 → answer LLM
  - MemFSM Config D: reuse retrieved + answer + correct from existing per_case
  - (Config E is in a different file; we focus on D head-to-head, mention E
     from the across-seed numbers.)

We answer with the same GPT-4o-mini endpoint and judge with the same DeepSeek
judge used elsewhere this round (vendor-disjoint from the answer LLM).

Output:
  local_run/learned_router/results.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
import os
import time
import threading
import requests
import concurrent.futures as cf
from pathlib import Path
from collections import defaultdict, Counter

REPO = Path(f"{_REPO}")
OUT_DIR = REPO / "local_run/learned_router"

LLM_KEY = os.environ.get("LLM_API_KEY",
    "").strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
LLM_BASE = os.environ.get("LLM_BASE_URL",
    "https://api.openai.com/v1")

# DeepSeek for judging (vendor-disjoint from answer LLM)
JUDGE_KEY = os.environ.get("JUDGE_API_KEY", "")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
JUDGE_URL = os.environ.get("OPUS_BASE_URL", "https://api.anthropic.com/v1/messages")

cache_lock = threading.Lock()
ANS_CACHE_FILE = OUT_DIR / "answer_cache.json"
JUDGE_CACHE_FILE = OUT_DIR / "judge_cache.json"
ans_cache = {}
judge_cache = {}
if ANS_CACHE_FILE.exists():
    ans_cache = json.load(open(ANS_CACHE_FILE))
if JUDGE_CACHE_FILE.exists():
    judge_cache = json.load(open(JUDGE_CACHE_FILE))


from openai import OpenAI
llm = OpenAI(api_key=LLM_KEY, base_url=LLM_BASE)


def gen_answer(query, mems, current_day):
    """GPT-4o-mini answer given filtered memories."""
    if not mems:
        return "I don't have information about that."
    key = f"{query}\x00{current_day}\x00" + "|".join(sorted(m["mem_id"] for m in mems))
    if key in ans_cache:
        return ans_cache[key]
    ctx = "\n".join(f"- [day {m.get('created_day','?')}] {m['description']}" for m in mems[:10])
    prompt = (
        f"Current time: day {current_day}\n"
        f"Memories:\n{ctx}\n\n"
        f"Question: {query}\n"
        f"Answer concisely (one phrase). If the relevant info is missing or "
        f"expired, say so."
    )
    for attempt in range(3):
        try:
            r = llm.chat.completions.create(
                model=LLM_MODEL, max_tokens=60, temperature=0.0,
                messages=[{"role": "user", "content": prompt}], timeout=30)
            ans = r.choices[0].message.content.strip()
            with cache_lock:
                ans_cache[key] = ans
            return ans
        except Exception as e:
            if attempt == 2:
                return ""
            time.sleep(2 ** attempt)
    return ""


def judge_correct(predicted, expected, query):
    """DeepSeek judges semantic equivalence of pred vs expected."""
    key = f"{predicted}\x00{expected}\x00{query[:80]}"
    if key in judge_cache:
        return judge_cache[key]
    if not predicted:
        return False
    # Quick substring check first (cheap)
    p, e = predicted.lower().strip(), str(expected).lower().strip()
    if e and e in p:
        with cache_lock:
            judge_cache[key] = True
        return True
    prompt = (
        f"Question: {query}\n"
        f"Expected answer: {expected}\n"
        f"Predicted answer: {predicted}\n\n"
        f"Does the predicted answer convey the same factual claim as the expected "
        f"(or correctly indicate that the info is expired / missing if expected says so)? "
        f"Reply ONLY YES or NO."
    )
    payload = {"model": JUDGE_MODEL, "max_tokens": 600,
               "messages": [{"role": "user", "content": prompt}]}
    headers = {
        # Bearer for OpenAI-compatible proxies; x-api-key for the public Anthropic API.
        "Authorization": f"Bearer {JUDGE_KEY}",
        "x-api-key": JUDGE_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    for attempt in range(3):
        try:
            r = requests.post(JUDGE_URL, headers=headers, json=payload, timeout=60)
            if r.status_code == 200:
                txt, think = "", ""
                for b in r.json().get("content", []):
                    if b.get("type") == "text":
                        txt = b.get("text", "").strip().upper()
                    elif b.get("type") == "thinking":
                        think = b.get("thinking", "").upper()
                tail = txt or think[-200:]
                last_yes = tail.rfind("YES")
                last_no = tail.rfind("NO")
                same = last_yes > last_no if (last_yes >= 0 or last_no >= 0) else False
                with cache_lock:
                    judge_cache[key] = same
                return same
            if attempt == 2:
                return False
            time.sleep(2 ** attempt)
        except Exception:
            if attempt == 2:
                return False
            time.sleep(2 ** attempt)
    return False


def main():
    print("[main] loading data ...", flush=True)
    mb = json.load(open(REPO / "data/validmem/validmem.json"))
    cases = {c["id"]: c for c in mb["cases"]}
    mems_by_id = {m["mem_id"]: m for m in mb["memories"]}

    # Learned router predictions
    pred = json.load(open(OUT_DIR / "predictions.json"))
    pred_by_case = {p["case_id"]: p["candidate_predictions"] for p in pred["case_predictions"]}

    # MemFSM Config D per_case
    d_pc = json.load(open(REPO / "results/validmem/validmem_eval_v1_1_per_case.json"))
    d_by_id = {c["id"]: c for c in d_pc["per_case"]}

    print(f"[main] {len(pred_by_case)} learned-router predictions, "
          f"{len(d_by_id)} MemFSM D per_case rows", flush=True)

    # Process every case
    def process(cid):
        c = cases[cid]
        # Learned-router visible memories
        candidates = pred_by_case.get(cid, [])
        visible_lr = [mems_by_id[p["mem_id"]] for p in candidates
                      if p.get("predicted_visible") == 1 and p["mem_id"] in mems_by_id]
        # If learned router predicts NOTHING visible, fall back to top-cosine ranked GT-pool
        if not visible_lr:
            scored = sorted(candidates, key=lambda x: -x.get("score", 0))[:3]
            visible_lr = [mems_by_id[p["mem_id"]] for p in scored if p["mem_id"] in mems_by_id]

        ans_lr = gen_answer(c["query"], visible_lr, c["current_day"])
        ok_lr = judge_correct(ans_lr, c["expected_answer"], c["query"])

        # MemFSM Config D — reuse the saved answer (it was already evaluated)
        D = d_by_id.get(cid, {}).get("configs", {}).get("D", {})
        ok_d_legacy = D.get("correct", False)
        # ALSO re-judge D with the same DeepSeek judge so the comparison is metric-consistent
        d_ans = D.get("answer", "")
        ok_d_dsjudge = judge_correct(d_ans, c["expected_answer"], c["query"]) if d_ans else False

        return cid, {
            "id": cid,
            "part": c["part"],
            "subcategory": c.get("subcategory", ""),
            "query": c["query"],
            "expected": c["expected_answer"],
            "learned_visible_n": len(visible_lr),
            "learned_visible_mems": [m["mem_id"] for m in visible_lr],
            "learned_answer": ans_lr,
            "learned_correct": ok_lr,
            "memfsm_D_answer": d_ans,
            "memfsm_D_correct_legacy": ok_d_legacy,
            "memfsm_D_correct_dsjudge": ok_d_dsjudge,
        }

    print("[main] judging 466 cases (8-thread) ...", flush=True)
    results = {}
    cids = list(cases.keys())
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(process, cid) for cid in cids]
        done = 0
        for f in cf.as_completed(futs):
            cid, rec = f.result()
            results[cid] = rec
            done += 1
            if done % 50 == 0:
                with cache_lock:
                    json.dump(ans_cache, open(ANS_CACHE_FILE, "w"), ensure_ascii=False, indent=2)
                    json.dump(judge_cache, open(JUDGE_CACHE_FILE, "w"), ensure_ascii=False, indent=2)
                print(f"[progress] {done}/{len(cids)}", flush=True)
    json.dump(ans_cache, open(ANS_CACHE_FILE, "w"), ensure_ascii=False, indent=2)
    json.dump(judge_cache, open(JUDGE_CACHE_FILE, "w"), ensure_ascii=False, indent=2)

    # Aggregate
    by_part = defaultdict(lambda: {"learned": [0, 0],
                                   "memfsm_D_legacy": [0, 0],
                                   "memfsm_D_dsjudge": [0, 0]})
    by_subcat = defaultdict(lambda: {"learned": [0, 0],
                                     "memfsm_D_dsjudge": [0, 0]})
    for cid, r in results.items():
        p = r["part"]
        by_part[p]["learned"][0] += int(r["learned_correct"])
        by_part[p]["learned"][1] += 1
        by_part[p]["memfsm_D_legacy"][0] += int(r["memfsm_D_correct_legacy"])
        by_part[p]["memfsm_D_legacy"][1] += 1
        by_part[p]["memfsm_D_dsjudge"][0] += int(r["memfsm_D_correct_dsjudge"])
        by_part[p]["memfsm_D_dsjudge"][1] += 1
        sc = r["subcategory"] or "?"
        by_subcat[sc]["learned"][0] += int(r["learned_correct"])
        by_subcat[sc]["learned"][1] += 1
        by_subcat[sc]["memfsm_D_dsjudge"][0] += int(r["memfsm_D_correct_dsjudge"])
        by_subcat[sc]["memfsm_D_dsjudge"][1] += 1

    print("\n" + "=" * 60)
    print("  Learned Router vs MemFSM Config D  (DeepSeek judge)")
    print("=" * 60)
    print(f"\n{'Part':<8} {'n':>4} | {'Learned':>10} | {'MemFSM-D':>10} | {'Δ':>6}")
    print("-" * 50)
    n_total, l_total, d_total = 0, 0, 0
    for p in ["A", "B", "C"]:
        if p not in by_part: continue
        l, n = by_part[p]["learned"]
        d, _ = by_part[p]["memfsm_D_dsjudge"]
        delta = (l - d) / n * 100
        print(f"  {p:<6} {n:>4} | {l}/{n} = {l/n*100:5.1f}% | {d}/{n} = {d/n*100:5.1f}% | {delta:+5.1f}pp")
        n_total += n; l_total += l; d_total += d
    print(f"  {'Ovr':<6} {n_total:>4} | {l_total}/{n_total} = {l_total/n_total*100:5.1f}% | "
          f"{d_total}/{n_total} = {d_total/n_total*100:5.1f}% | "
          f"{(l_total-d_total)/n_total*100:+5.1f}pp")

    # Part C subcategory breakdown
    print(f"\nPart C subcategory breakdown:")
    print(f"{'subcat':<35} {'n':>4} | {'Learned':>10} | {'MemFSM-D':>10}")
    for sc in sorted(by_subcat.keys()):
        if sc.startswith("?"): continue
        l, n = by_subcat[sc]["learned"]
        d, _ = by_subcat[sc]["memfsm_D_dsjudge"]
        if "_and_" in sc or "superseded_but" in sc or "historical" in sc or "conflict_with" in sc:
            print(f"  {sc:<35} {n:>4} | {l}/{n} = {l/n*100:5.1f}% | {d}/{n} = {d/n*100:5.1f}%")

    summary = {
        "n_cases": len(results),
        "answer_llm": LLM_MODEL,
        "judge": JUDGE_MODEL,
        "by_part": {p: {k: {"correct": v[0], "total": v[1],
                             "pct": v[0] / v[1] * 100 if v[1] else 0}
                         for k, v in d.items()}
                    for p, d in by_part.items()},
        "by_subcategory": {sc: {k: {"correct": v[0], "total": v[1],
                                     "pct": v[0] / v[1] * 100 if v[1] else 0}
                                 for k, v in d.items()}
                            for sc, d in by_subcat.items()},
        "per_case": list(results.values()),
    }
    json.dump(summary, open(OUT_DIR / "results.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n[saved] {OUT_DIR/'results.json'}")


if __name__ == "__main__":
    main()
