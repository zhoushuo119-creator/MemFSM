#!/usr/bin/env python3
"""
consensus_4family.py — 4-family gold-source agreement analysis.

Families:
  1. Original 3-source consensus = sonnet + gpt4o + gemini (already in
     s1_multisource_answers.json's `consensus_matches_original`)
  2. Qwen3 (Part C only, from s6_qwen3_gold_judge_partc.json) — judged
     against original_expected via fresh DeepSeek judge here
  3. DeepSeek-V3 (this round, gold_deepseek.json) — judged via DeepSeek

For each case we compute:
   agree_3src        : original sonnet/gpt4o/gemini consensus matches original
   agree_qwen3       : qwen3 gold semantically same as original
   agree_deepseek    : deepseek gold semantically same as original

Categories:
   all_4_agree       : (a) all four families say "same"
   qwen3_isolated    : 3src + DS agree (= "same"), Qwen3 disagrees (= Qwen3 limitation)
   3src_isolated     : Qwen3 + DS agree (=NOT same as original), 3src says same
                        → KEY METRIC: original 3-source biased
   ds_isolated       : 3src + Qwen3 agree, DS lone disagreement
   other             : any other split

Output:
   local_run/deepseek_gold/validmem_4family_results.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
import os
import threading
import time
import requests
import concurrent.futures as cf
from pathlib import Path

REPO = Path(f"{_REPO}")
OUT_DIR = REPO / "local_run/deepseek_gold"

JUDGE_KEY = os.environ.get("JUDGE_API_KEY", "")
JUDGE_MODEL_ID = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")
JUDGE_URL = os.environ.get("OPUS_BASE_URL", "https://api.anthropic.com/v1/messages")

JUDGE_CACHE_FILE = OUT_DIR / "judge_cache.json"
judge_cache = {}
if JUDGE_CACHE_FILE.exists():
    judge_cache = json.load(open(JUDGE_CACHE_FILE))
cache_lock = threading.Lock()


def judge_same(gold_a: str, gold_b: str, query: str = "") -> bool:
    """DeepSeek-V3 judges semantic equivalence of two gold answers."""
    if not gold_a or not gold_b:
        return False
    key = f"{gold_a}\x00{gold_b}"
    if key in judge_cache:
        return judge_cache[key]
    prompt = (
        f"Question: {query}\n"
        f"Answer A: {gold_a}\n"
        f"Answer B: {gold_b}\n\n"
        f"Are A and B semantically equivalent (same meaning, same factual claim, "
        f"or both indicating expired / no information)? Reply ONLY YES or NO."
    )
    payload = {"model": JUDGE_MODEL_ID, "max_tokens": 600,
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
                # DeepSeek-V3 thinking model: text block has the YES/NO; thinking has the reasoning.
                txt = ""
                think = ""
                for b in r.json().get("content", []):
                    if b.get("type") == "text":
                        txt = b.get("text", "").strip().upper()
                    elif b.get("type") == "thinking":
                        think = b.get("thinking", "").upper()
                # Prefer text; fallback to scanning last lines of thinking for "YES"/"NO"
                tail = txt or think[-200:]
                # Look for the LAST occurrence of YES or NO
                last_yes = tail.rfind("YES")
                last_no = tail.rfind("NO")
                if last_yes < 0 and last_no < 0:
                    return False
                same = last_yes > last_no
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
    # 1. Load all gold sources
    mb = json.load(open(REPO / "data/validmem/validmem.json"))
    cases = {c["id"]: c for c in mb["cases"]}

    s1 = json.load(open(REPO / "results/validmem/s1_multisource_answers.json"))
    s1_by_id = {r["id"]: r for r in s1["results"]}

    s6 = json.load(open(REPO / "results/validmem/s6_qwen3_gold_judge_partc.json"))
    s6_by_id = {r["id"]: r for r in s6["results"]}

    ds_gold = json.load(open(OUT_DIR / "gold_deepseek.json"))
    ds_by_id = {r["id"]: r for r in ds_gold["results"]}

    # 2. For each case, compute 3 booleans
    print(f"[consensus] judging {len(cases)} cases ...", flush=True)

    def get_agree(cid):
        c = cases[cid]
        orig = c["expected_answer"]
        s1r = s1_by_id.get(cid, {})
        s6r = s6_by_id.get(cid)
        dsr = ds_by_id.get(cid, {})
        # 3-source: pre-computed in s1
        agree_3src = bool(s1r.get("consensus_matches_original", False))
        # Qwen3 (only for Part C cases): judge qwen3_gold vs original
        qwen3_gold = s6r["qwen3_gold"] if s6r else None
        agree_qwen3 = judge_same(qwen3_gold, orig, c["query"]) if qwen3_gold else None
        # DeepSeek
        ds_gold_str = dsr.get("deepseek_gold", "")
        # Skip cases where DeepSeek regen failed (empty or HTTP_ marker)
        if not ds_gold_str or ds_gold_str.startswith("<HTTP_") or ds_gold_str.startswith("<EXC_"):
            agree_ds = None
        else:
            agree_ds = judge_same(ds_gold_str, orig, c["query"])
        return cid, {
            "id": cid,
            "part": c["part"],
            "subcategory": c.get("subcategory", ""),
            "query": c["query"],
            "original_expected": orig,
            "qwen3_gold": qwen3_gold,
            "deepseek_gold": ds_gold_str,
            "agree_3src": agree_3src,
            "agree_qwen3": agree_qwen3,  # None if not Part C
            "agree_deepseek": agree_ds,
        }

    results = {}
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        futures = [ex.submit(get_agree, cid) for cid in cases]
        done = 0
        for f in cf.as_completed(futures):
            cid, rec = f.result()
            results[cid] = rec
            done += 1
            if done % 100 == 0:
                with cache_lock:
                    json.dump(judge_cache, open(JUDGE_CACHE_FILE, "w"),
                              ensure_ascii=False, indent=2)
                print(f"[consensus] {done}/{len(cases)} judged", flush=True)
    json.dump(judge_cache, open(JUDGE_CACHE_FILE, "w"),
              ensure_ascii=False, indent=2)

    # 3. Aggregate categories
    all_records = list(results.values())
    n = len(all_records)

    def categorise(r):
        a3 = r["agree_3src"]
        aq = r["agree_qwen3"]
        ad = r["agree_deepseek"]
        if ad is None:
            return "ds_unavailable"
        # Only do 4-family logic when Qwen3 covered (Part C, n=100)
        if aq is None:
            # 3-way: 3src vs DS only
            if a3 and ad: return "ds_3src_agree"
            if a3 and not ad: return "ds_disagrees_3src"
            if not a3 and ad: return "ds_agrees_3src_disagrees_orig"
            return "all_disagree"
        if a3 and aq and ad:
            return "all_4_agree"
        if a3 and ad and not aq:
            return "qwen3_isolated"      # support "Qwen3 limitation"
        if not a3 and aq and ad:
            return "3src_isolated"       # KEY: original 3-source biased
        if a3 and aq and not ad:
            return "ds_isolated"
        return "other_split"

    from collections import Counter, defaultdict
    cats = Counter()
    cats_by_part = defaultdict(Counter)
    cats_by_subcat = defaultdict(Counter)
    for r in all_records:
        cat = categorise(r)
        r["category"] = cat
        cats[cat] += 1
        cats_by_part[r["part"]][cat] += 1
        cats_by_subcat[r.get("subcategory", "?")][cat] += 1

    # 4. Per the task brief: focus on Part C superseded_but_new_expired (~25)
    sbnE = [r for r in all_records
            if r["part"] == "C" and r["subcategory"] == "superseded_but_new_expired"]
    sbnE_cats = Counter(r["category"] for r in sbnE)

    # 5. Re-evaluate Config D Part C accuracy on 4-family-consensus subset
    # For Part C cases where all 4 agree (or 3src+DS agree if not Part C-Qwen3 covered)
    # use s6's `orig_correct` (Config D's correctness on each Part C case)
    partc = [r for r in all_records if r["part"] == "C"]
    consensus_partc = [r for r in partc if r["category"] == "all_4_agree"]
    # Look up Config D correctness in s6
    d_correct_orig = 0
    d_correct_consensus = 0
    for r in partc:
        s6r = s6_by_id.get(r["id"])
        if s6r:
            if s6r.get("orig_correct"):
                d_correct_orig += 1
    for r in consensus_partc:
        s6r = s6_by_id.get(r["id"])
        if s6r and s6r.get("orig_correct"):
            d_correct_consensus += 1
    partc_orig_acc = d_correct_orig / len(partc) * 100 if partc else 0
    partc_cons_acc = (d_correct_consensus / len(consensus_partc) * 100
                      if consensus_partc else 0)

    # 6. Output
    out = {
        "n_cases": n,
        "n_part_c": len(partc),
        "n_part_c_qwen3_covered": sum(1 for r in partc if r["agree_qwen3"] is not None),
        "model_deepseek": JUDGE_MODEL_ID,
        "categories_overall": dict(cats),
        "categories_by_part": {p: dict(c) for p, c in cats_by_part.items()},
        "categories_by_subcategory": {s: dict(c) for s, c in cats_by_subcat.items()},
        "key_metric_3src_isolated_pct_partc": (
            cats_by_part["C"].get("3src_isolated", 0) /
            (sum(cats_by_part["C"].values()) -
             cats_by_part["C"].get("ds_3src_agree", 0) -
             cats_by_part["C"].get("ds_disagrees_3src", 0) -
             cats_by_part["C"].get("ds_agrees_3src_disagrees_orig", 0) -
             cats_by_part["C"].get("all_disagree", 0)) * 100
            if cats_by_part["C"].get("3src_isolated", 0) else 0
        ),
        "consensus_rate_partc_4family": (
            cats_by_part["C"].get("all_4_agree", 0) / len(partc) * 100
            if partc else 0
        ),
        "qwen3_isolated_count_partc": cats_by_part["C"].get("qwen3_isolated", 0),
        "3src_isolated_count_partc": cats_by_part["C"].get("3src_isolated", 0),
        "ds_isolated_count_partc": cats_by_part["C"].get("ds_isolated", 0),
        "superseded_but_new_expired_breakdown": {
            "n": len(sbnE),
            "categories": dict(sbnE_cats),
        },
        "config_d_partc_orig_accuracy_pct": partc_orig_acc,
        "config_d_partc_4family_consensus_accuracy_pct": partc_cons_acc,
        "config_d_partc_consensus_n": len(consensus_partc),
        "per_case": all_records,
    }
    json.dump(out, open(OUT_DIR / "validmem_4family_results.json", "w"),
              ensure_ascii=False, indent=2)

    # Brief stdout summary
    print(f"\n{'='*60}\n  4-FAMILY CONSENSUS SUMMARY\n{'='*60}")
    print(f"  total cases (3src vs DS): {n}")
    for k, v in cats.most_common():
        print(f"    {k:35s} {v:>4}")
    print(f"\n  Part C ({len(partc)} cases, Qwen3 covered):")
    for k, v in cats_by_part["C"].most_common():
        print(f"    {k:35s} {v:>4}")
    print(f"\n  KEY METRIC — 3src_isolated count Part C: "
          f"{cats_by_part['C'].get('3src_isolated', 0)} "
          f"({out['key_metric_3src_isolated_pct_partc']:.1f}% of 4-family-resolved Part C)")
    print(f"\n  superseded_but_new_expired (n={len(sbnE)}):")
    for k, v in sbnE_cats.most_common():
        print(f"    {k:35s} {v:>3}")
    print(f"\n  Config D Part C acc:")
    print(f"    on full Part C (n={len(partc)}):                {partc_orig_acc:.1f}%")
    print(f"    on 4-family consensus subset (n={len(consensus_partc)}): {partc_cons_acc:.1f}%")
    print(f"\n  saved: {OUT_DIR/'validmem_4family_results.json'}")


if __name__ == "__main__":
    main()
