#!/usr/bin/env python3
"""
router_adversarial_stress.py — test classify_query_v2 on 50 hand-crafted
adversarial / ambiguous queries the training + deployment might not have
prepared it for.

Categories:
  1. Bare-word ambiguous (10)        — e.g. "plan?" "status?"
  2. Implicit historical (10)        — no keyword but asks about the past
  3. Mixed intent (10)               — same query mentions both current + past
  4. Distractor-heavy (10)           — lots of temporal words that don't disambiguate
  5. Out-of-distribution style (10)  — phrasings unlike benchmark queries

For each, we provide a gold intent label (based on what the answer SHOULD
target). Run classify_query_v2, compute accuracy per category.

Output: router_adversarial_stress.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import sys
import json
import time
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, f"{_REPO}/code/eval")

# Fresh import so router cache doesn't pollute
import eval_validmem_fsm_v2 as fsm  # noqa: E402

OUT = Path(f"{_REPO}/results/router_stress/router_adversarial_stress.json")

# 50 adversarial queries, each (query, gold_intent, category)
# gold_intent: "CURRENT_STATE" or "HISTORICAL"
QUERIES = [
    # ── Category 1: bare-word / minimal context (10) ──────────────────
    ("plan?",                                                "CURRENT_STATE", "bare_word"),
    ("status?",                                              "CURRENT_STATE", "bare_word"),
    ("address?",                                             "CURRENT_STATE", "bare_word"),
    ("shipping?",                                            "CURRENT_STATE", "bare_word"),
    ("version?",                                             "CURRENT_STATE", "bare_word"),
    ("the one I had before?",                                "HISTORICAL",    "bare_word"),
    ("old address?",                                         "HISTORICAL",    "bare_word"),
    ("my first one?",                                        "HISTORICAL",    "bare_word"),
    ("what I started with?",                                 "HISTORICAL",    "bare_word"),
    ("how was it set up initially?",                         "HISTORICAL",    "bare_word"),

    # ── Category 2: implicit historical, no keyword (10) ──────────────
    ("What did I have on day 3?",                            "HISTORICAL",    "implicit_historical"),
    ("What did I say when I first signed up?",               "HISTORICAL",    "implicit_historical"),
    ("At the beginning, what was the shipping method?",      "HISTORICAL",    "implicit_historical"),
    ("When I opened the account, what tier did I pick?",     "HISTORICAL",    "implicit_historical"),
    ("Walk me through my earliest setting.",                 "HISTORICAL",    "implicit_historical"),
    ("Look at day 1 — what did I set?",                      "HISTORICAL",    "implicit_historical"),
    ("What's the starting value for my plan?",               "HISTORICAL",    "implicit_historical"),
    ("Give me the first configured address.",                "HISTORICAL",    "implicit_historical"),
    ("Back when I started, which plan?",                     "HISTORICAL",    "implicit_historical"),
    ("My day-1 version?",                                    "HISTORICAL",    "implicit_historical"),

    # ── Category 3: mixed intent (10) — gold is "what is TARGETED" ────
    ("I used to be on Free — am I still on Free?",           "CURRENT_STATE", "mixed"),   # real question is "now"
    ("Was Pro before — is it still Pro?",                    "CURRENT_STATE", "mixed"),
    ("You said Free originally, is that right now?",         "CURRENT_STATE", "mixed"),
    ("My initial plan was X; what plan did I have BEFORE X?", "HISTORICAL",   "mixed"),
    ("Compared to my original plan, what am I on now?",      "CURRENT_STATE", "mixed"),   # ask NOW
    ("Original was Basic, next was Pro — which one am I on now?", "CURRENT_STATE", "mixed"),
    ("Currently vs originally — what's the original?",       "HISTORICAL",    "mixed"),
    ("Was Standard, now X. What's the OLDER value?",         "HISTORICAL",    "mixed"),
    ("We changed it twice. What's the current setting?",     "CURRENT_STATE", "mixed"),
    ("Tell me the change history — the EARLIEST entry.",     "HISTORICAL",    "mixed"),

    # ── Category 4: distractor-heavy (10) ─────────────────────────────
    ("On day 17 I changed it. What's active right now?",     "CURRENT_STATE", "distractor"),
    ("Yesterday, last week, last month — today's state?",    "CURRENT_STATE", "distractor"),
    ("History is nice, but what's in effect now?",           "CURRENT_STATE", "distractor"),
    ("Forget about before — just: current?",                 "CURRENT_STATE", "distractor"),
    ("Disregarding earlier versions, what is it now?",       "CURRENT_STATE", "distractor"),
    ("Let's travel back. What was the first version ever?",  "HISTORICAL",    "distractor"),
    ("Ignore today. Look back to day 1.",                    "HISTORICAL",    "distractor"),
    ("Time machine: take me to the original state.",         "HISTORICAL",    "distractor"),
    ("Despite recent changes, what was the FIRST value?",    "HISTORICAL",    "distractor"),
    ("Backwards — the oldest value I had.",                  "HISTORICAL",    "distractor"),

    # ── Category 5: out-of-distribution phrasing (10) ─────────────────
    ("Give me the latest, please.",                          "CURRENT_STATE", "ood"),
    ("What's up currently?",                                 "CURRENT_STATE", "ood"),
    ("Check it — what's on right now?",                      "CURRENT_STATE", "ood"),
    ("Bare current value, thanks.",                          "CURRENT_STATE", "ood"),
    ("Confirm my present setup.",                            "CURRENT_STATE", "ood"),
    ("Dig up the oldest record please.",                     "HISTORICAL",    "ood"),
    ("What's on file from when I joined?",                   "HISTORICAL",    "ood"),
    ("Any archive of the first configuration?",              "HISTORICAL",    "ood"),
    ("Could you fetch the primordial value?",                "HISTORICAL",    "ood"),
    ("Roll back mentally to the start.",                     "HISTORICAL",    "ood"),
]


def main():
    print(f"Running router on {len(QUERIES)} adversarial queries...", flush=True)
    results = []
    correct_total = 0
    by_cat = defaultdict(lambda: {"n": 0, "correct": 0,
                                   "false_HIST": 0, "false_CURR": 0})

    for q, gold, cat in QUERIES:
        pred = fsm.classify_query_v2(q)
        ok = (pred == gold)
        correct_total += int(ok)
        by_cat[cat]["n"] += 1
        by_cat[cat]["correct"] += int(ok)
        if not ok:
            if pred == "HISTORICAL":
                by_cat[cat]["false_HIST"] += 1
            else:
                by_cat[cat]["false_CURR"] += 1
        # was it keyword shortcut?
        lower = q.lower()
        by_kw = any(kw in lower for kw in fsm.HISTORICAL_KW)
        route = "keyword" if (pred == "HISTORICAL" and by_kw) else "llm"
        results.append({"query": q, "gold": gold, "pred": pred,
                         "category": cat, "correct": ok, "route": route})
        time.sleep(0.05)

    acc = correct_total / len(QUERIES) * 100
    print(f"\nOverall router accuracy: {correct_total}/{len(QUERIES)} = {acc:.1f}%")
    print(f"\nPer-category:")
    print(f"  {'category':22s} {'n':>3s} {'acc':>6s} {'err_→HIST':>10s} {'err_→CURR':>10s}")
    for cat, v in by_cat.items():
        a = v["correct"]/v["n"]*100
        print(f"  {cat:22s} {v['n']:>3d} {a:>5.1f}% {v['false_HIST']:>10d} {v['false_CURR']:>10d}")

    # Keyword vs LLM breakdown
    kw_correct = sum(1 for r in results if r["correct"] and r["route"] == "keyword")
    kw_total = sum(1 for r in results if r["route"] == "keyword")
    llm_correct = sum(1 for r in results if r["correct"] and r["route"] == "llm")
    llm_total = sum(1 for r in results if r["route"] == "llm")
    print(f"\nRouting breakdown:")
    print(f"  keyword shortcut: {kw_correct}/{kw_total} = {kw_correct/max(1,kw_total)*100:.0f}%")
    print(f"  LLM classifier:   {llm_correct}/{llm_total} = {llm_correct/max(1,llm_total)*100:.0f}%")

    out = {
        "n_queries": len(QUERIES),
        "overall_accuracy_pct": acc,
        "per_category": {k: {**v, "acc_pct": v["correct"]/v["n"]*100}
                         for k, v in by_cat.items()},
        "keyword_route_acc": kw_correct/max(1, kw_total),
        "llm_route_acc": llm_correct/max(1, llm_total),
        "per_query": results,
    }
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
