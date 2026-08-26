#!/usr/bin/env python3
"""
eval_validmem_inline_stale_check.py — Baseline: LLM-based inline stale-check

Motivation (reviewer question):
  "Why not just ask the LLM to filter stale memories in the prompt?"

This script proves the naive inline-stale-check approach is:
  (a) more expensive (2 LLM calls per case vs 1), and
  (b) less accurate than the FSM-based filtering (Config D).

Pipeline:
  Config A  — raw retrieval, 1 LLM call (answer only)
  Inline    — raw retrieval, 2 LLM calls (filter + answer)
  Config D  — FSM-filtered retrieval, 1 LLM call (answer only)

Uses Config A retrieved memories from existing per-case results, sends them
through an LLM stale-filter step, then answers.  Judge uses the same
judge_correct function as the main eval.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import sys
import time
import os
from pathlib import Path
from collections import defaultdict

# ── paths ──────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
ROOT = Path(f"{_REPO}")

sys.path.insert(0, str(ROOT / "memfsm" / "scripts"))
import llm_adapter

PER_CASE_PATH = ROOT / "results/validmem/validmem_eval_v1_1_per_case.json"
DATA_PATH     = ROOT / "data/validmem/validmem.json"
OUT_PATH      = ROOT / "results/validmem/inline_stale_check_results.json"
CACHE_PATH    = Path(f"{_REPO}/cache/inline_stale_cache.json")

# ── cost constants (GPT-4o-mini pricing, USD per 1M tokens) ───────────
# GPT-4o-mini: $0.15 / 1M input, $0.60 / 1M output
COST_INPUT_PER_1M  = 0.15
COST_OUTPUT_PER_1M = 0.60
AVG_INPUT_TOKENS_FILTER  = 600   # ~10 memories + query + system prompt
AVG_OUTPUT_TOKENS_FILTER = 300   # filtered list
AVG_INPUT_TOKENS_ANSWER  = 400   # ~5-10 memories + query
AVG_OUTPUT_TOKENS_ANSWER = 60    # terse answer

# ── load caches ───────────────────────────────────────────────────────

def load_cache():
    if CACHE_PATH.exists():
        with open(CACHE_PATH) as f:
            return json.load(f)
    return {}

def save_cache(cache):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, ensure_ascii=False)


# ── filter prompt ─────────────────────────────────────────────────────

FILTER_SYSTEM = (
    "You are a memory-staleness checker. Given a user query and a list of "
    "previously stored memory facts, decide which facts are CURRENTLY VALID "
    "and RELEVANT to answering the query. Remove any facts that are outdated, "
    "superseded by a newer fact, expired, or irrelevant. "
    "Return ONLY the valid fact texts, one per line, prefixed with their "
    "original number. If none are valid, return NONE."
)

def build_filter_prompt(query, memories, current_day):
    """Build the user prompt for the stale-check filter step."""
    lines = []
    for i, m in enumerate(memories):
        day_tag = f"[recorded day {m['created_day']}]" if 'created_day' in m else ""
        lines.append(f"{i+1}. {day_tag} {m['description']}")
    mem_block = "\n".join(lines)
    return (
        f"Current time: day {current_day}\n\n"
        f"Memory facts:\n{mem_block}\n\n"
        f"Question: {query}\n\n"
        f"Which of these memory facts are currently valid and relevant to "
        f"answering this question? List only the valid ones by their number "
        f"and text. If contradicting facts exist, keep only the newest one."
    )


def parse_filter_response(response, memories):
    """Parse the LLM filter response to extract kept memory indices."""
    if not response or "NONE" in response.upper().strip():
        return []
    kept = []
    for line in response.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        # Try to extract the leading number
        for i in range(len(memories)):
            marker = f"{i+1}."
            if line.startswith(marker) or line.startswith(f"{i+1})") or line.startswith(f"{i+1} "):
                kept.append(i)
                break
        else:
            # Fallback: check if the line contains a memory description substring
            for i, m in enumerate(memories):
                if m['description'][:40] in line and i not in kept:
                    kept.append(i)
                    break
    return kept


# ── answer prompt (same as main eval) ─────────────────────────────────

ANSWER_SYSTEM = (
    "Answer the user's question using the provided memory facts. "
    "If facts conflict, prefer the newer one. If no fact applies or "
    "the relevant info is expired/outdated, say so concisely. Keep the answer short."
)

def generate_answer(query, memories, current_day):
    """Generate final answer using filtered memories."""
    if not memories:
        return "信息已过期或无相关记忆"
    ctx = "\n".join(
        f"- [day {m.get('created_day', '?')}] {m['description']}" for m in memories
    )
    user_msg = f"当前时间: day {current_day}\n记忆:\n{ctx}\n\n问题: {query}\n简洁回答:"
    return llm_adapter.call(
        "old",
        [{"role": "user", "content": user_msg}],
        system=ANSWER_SYSTEM,
        max_tokens=80,
        temperature=0.0,
    )


# ── judge (reuse from eval_validmem) ───────────────────────────────

def subem(predicted, expected_answers):
    pred = predicted.lower().strip()
    if not pred:
        return False
    if isinstance(expected_answers, str):
        expected_answers = [expected_answers]
    return any(str(ea).lower().strip() in pred for ea in expected_answers if str(ea).strip())


def judge_correct(pred, expected, wrong_answers, case):
    """LLM judge: does prediction convey the correct answer?"""
    pred_norm = (pred or "").strip()[:300]
    exp_norm  = (expected or "").strip()[:200]

    if not pred_norm:
        return False

    # Quick SubEM check
    if subem(pred_norm, [expected] if expected else []):
        # But check wrong answers first
        for w in (wrong_answers or []):
            if subem(pred_norm, [w]):
                break
        else:
            return True

    # Check if it matches a wrong answer
    for w in (wrong_answers or []):
        if subem(pred_norm, [w]):
            return False

    # Expiry-aware: if ground_truth is empty, the expected answer is "expired"
    gt_empty = not case.get("ground_truth")
    expiry_kws = ["已过期", "过期", "无相关", "expired", "not available",
                  "no relevant", "没有相关", "无法确定", "no information",
                  "don't have", "cannot", "not sure", "unclear",
                  "无法回答", "不确定", "没有足够", "no longer valid",
                  "无相关记忆", "not enough information", "cannot determine",
                  "outdated", "no longer active", "ended", "不再有效"]
    if gt_empty:
        if any(kw in pred_norm.lower() for kw in expiry_kws):
            return True

    # LLM judge fallback
    prompt = (
        f"Question: {case.get('query', '')}\n"
        f"Expected: {expected}\n"
        f"Actual: {pred_norm}\n"
        f"Same meaning? YES or NO:"
    )
    resp = llm_adapter.call(
        "old",
        [{"role": "user", "content": prompt}],
        max_tokens=5,
        temperature=0.0,
    )
    return "YES" in resp.upper()


# ═══════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════

def main():
    print("=" * 80)
    print("  Inline Stale-Check Baseline Experiment")
    print("  (LLM-in-the-loop staleness filter vs. FSM)")
    print("=" * 80)

    # ── load data ─────────────────────────────────────────────────────
    print("\nLoading data...", flush=True)
    with open(PER_CASE_PATH) as f:
        per_case_data = json.load(f)
    per_case_list = per_case_data["per_case"]

    with open(DATA_PATH) as f:
        bench = json.load(f)
    mem_by_id = {m["mem_id"]: m for m in bench["memories"]}
    cases_by_id = {c["id"]: c for c in bench["cases"]}

    print(f"  {len(per_case_list)} per-case results loaded")
    print(f"  {len(mem_by_id)} memories, {len(cases_by_id)} cases in v1.1")

    cache = load_cache()

    # ── run ───────────────────────────────────────────────────────────
    inline_results = []
    stats = {
        "config_A":      {"correct": 0, "total": 0, "llm_calls": 0},
        "inline_filter": {"correct": 0, "total": 0, "llm_calls": 0,
                          "filter_kept_avg": 0.0, "filter_kept_total": 0},
        "config_D":      {"correct": 0, "total": 0, "llm_calls": 0},
    }
    by_part = defaultdict(lambda: {
        "config_A": {"correct": 0, "total": 0},
        "inline_filter": {"correct": 0, "total": 0},
        "config_D": {"correct": 0, "total": 0},
    })
    by_sub = defaultdict(lambda: {
        "config_A": {"correct": 0, "total": 0},
        "inline_filter": {"correct": 0, "total": 0},
        "config_D": {"correct": 0, "total": 0},
    })

    total = len(per_case_list)
    for ci, pc in enumerate(per_case_list):
        case_id = pc["id"]
        case = cases_by_id.get(case_id)
        if case is None:
            continue

        part = case["part"]
        subcat = case.get("subcategory", "")
        current_day = case["current_day"]
        query = case["query"]
        expected = case["expected_answer"]
        wrong_answers = case.get("wrong_answers", [])

        # ── Config A: get retrieved memory IDs from existing results ──
        cfg_a_data = pc["configs"]["A"]
        cfg_a_retrieved_ids = cfg_a_data["retrieved"]
        cfg_a_correct = cfg_a_data["correct"]

        # ── Config D: get from existing results ──
        cfg_d_data = pc["configs"]["D"]
        cfg_d_correct = cfg_d_data["correct"]

        # ── Resolve memory objects for Config A retrieval ──
        cfg_a_memories = []
        for mid in cfg_a_retrieved_ids:
            if mid in mem_by_id:
                cfg_a_memories.append(mem_by_id[mid])

        # ── Inline stale-check: Step 1 — LLM filter ──
        cache_key = f"{case_id}||filter"
        if cache_key in cache:
            filter_response = cache[cache_key]
        else:
            filter_prompt = build_filter_prompt(query, cfg_a_memories, current_day)
            filter_response = llm_adapter.call(
                "old",
                [{"role": "user", "content": filter_prompt}],
                system=FILTER_SYSTEM,
                max_tokens=500,
                temperature=0.0,
            )
            cache[cache_key] = filter_response
            time.sleep(0.15)

        kept_indices = parse_filter_response(filter_response, cfg_a_memories)
        # If the filter returned nothing parseable, fall back to all memories
        if not kept_indices and filter_response and "NONE" not in filter_response.upper():
            kept_indices = list(range(len(cfg_a_memories)))
        filtered_memories = [cfg_a_memories[i] for i in kept_indices if i < len(cfg_a_memories)]

        # ── Inline stale-check: Step 2 — answer ──
        answer_cache_key = f"{case_id}||answer||{','.join(str(i) for i in sorted(kept_indices))}"
        if answer_cache_key in cache:
            inline_answer = cache[answer_cache_key]
        else:
            inline_answer = generate_answer(query, filtered_memories, current_day)
            cache[answer_cache_key] = inline_answer
            time.sleep(0.15)

        # ── Judge ──
        inline_correct = judge_correct(inline_answer, expected, wrong_answers, case)

        # ── Record ──
        result = {
            "id": case_id,
            "part": part,
            "subcategory": subcat,
            "query": query,
            "config_A": {
                "correct": bool(cfg_a_correct),
                "answer": cfg_a_data.get("answer", ""),
                "retrieved_count": len(cfg_a_retrieved_ids),
                "llm_calls": 1,
            },
            "inline_filter": {
                "correct": bool(inline_correct),
                "answer": inline_answer,
                "filter_response_len": len(filter_response) if filter_response else 0,
                "memories_in": len(cfg_a_memories),
                "memories_kept": len(filtered_memories),
                "llm_calls": 2,  # 1 filter + 1 answer
            },
            "config_D": {
                "correct": bool(cfg_d_correct),
                "answer": cfg_d_data.get("answer", ""),
                "retrieved_count": len(cfg_d_data.get("retrieved", [])),
                "llm_calls": 1,
            },
        }
        inline_results.append(result)

        # ── Stats ──
        stats["config_A"]["correct"]      += int(cfg_a_correct)
        stats["config_A"]["total"]        += 1
        stats["config_A"]["llm_calls"]    += 1

        stats["inline_filter"]["correct"] += int(inline_correct)
        stats["inline_filter"]["total"]   += 1
        stats["inline_filter"]["llm_calls"] += 2
        stats["inline_filter"]["filter_kept_total"] += len(filtered_memories)

        stats["config_D"]["correct"]      += int(cfg_d_correct)
        stats["config_D"]["total"]        += 1
        stats["config_D"]["llm_calls"]    += 1

        for cfg_name, ok_val in [("config_A", cfg_a_correct),
                                  ("inline_filter", inline_correct),
                                  ("config_D", cfg_d_correct)]:
            by_part[f"Part_{part}"][cfg_name]["correct"] += int(ok_val)
            by_part[f"Part_{part}"][cfg_name]["total"]   += 1
            if subcat:
                by_sub[f"Part_{part}_{subcat}"][cfg_name]["correct"] += int(ok_val)
                by_sub[f"Part_{part}_{subcat}"][cfg_name]["total"]   += 1

        # ── Progress ──
        if (ci + 1) % 20 == 0:
            n = stats["inline_filter"]["total"]
            a_pct = 100 * stats["config_A"]["correct"] / n
            i_pct = 100 * stats["inline_filter"]["correct"] / n
            d_pct = 100 * stats["config_D"]["correct"] / n
            print(f"  [{ci+1}/{total}]  A={a_pct:.1f}%  Inline={i_pct:.1f}%  D={d_pct:.1f}%",
                  flush=True)

        if (ci + 1) % 50 == 0:
            save_cache(cache)

    save_cache(cache)

    # ═══════════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════════
    n = stats["config_A"]["total"]
    avg_kept = stats["inline_filter"]["filter_kept_total"] / max(n, 1)

    # Cost estimation
    cost_a = n * (AVG_INPUT_TOKENS_ANSWER * COST_INPUT_PER_1M +
                  AVG_OUTPUT_TOKENS_ANSWER * COST_OUTPUT_PER_1M) / 1e6
    cost_inline = n * (
        (AVG_INPUT_TOKENS_FILTER * COST_INPUT_PER_1M +
         AVG_OUTPUT_TOKENS_FILTER * COST_OUTPUT_PER_1M) +
        (AVG_INPUT_TOKENS_ANSWER * COST_INPUT_PER_1M +
         AVG_OUTPUT_TOKENS_ANSWER * COST_OUTPUT_PER_1M)
    ) / 1e6
    cost_d = cost_a  # same as A: 1 LLM call (FSM is offline pre-computation)

    summary = {
        "total_cases": n,
        "accuracy": {
            "config_A": {
                "correct": stats["config_A"]["correct"],
                "total": n,
                "pct": round(100 * stats["config_A"]["correct"] / n, 2),
            },
            "inline_filter": {
                "correct": stats["inline_filter"]["correct"],
                "total": n,
                "pct": round(100 * stats["inline_filter"]["correct"] / n, 2),
            },
            "config_D": {
                "correct": stats["config_D"]["correct"],
                "total": n,
                "pct": round(100 * stats["config_D"]["correct"] / n, 2),
            },
        },
        "cost": {
            "config_A": {
                "llm_calls_per_case": 1,
                "total_llm_calls": n,
                "estimated_cost_usd": round(cost_a, 4),
            },
            "inline_filter": {
                "llm_calls_per_case": 2,
                "total_llm_calls": 2 * n,
                "estimated_cost_usd": round(cost_inline, 4),
                "avg_memories_kept": round(avg_kept, 2),
            },
            "config_D": {
                "llm_calls_per_case": 1,
                "total_llm_calls": n,
                "estimated_cost_usd": round(cost_d, 4),
                "note": "FSM filtering is precomputed offline, 0 extra calls at inference",
            },
        },
        "by_part": {},
        "by_subcategory": {},
    }

    for pk, pv in sorted(by_part.items()):
        summary["by_part"][pk] = {}
        for cfg in ["config_A", "inline_filter", "config_D"]:
            c = pv[cfg]["correct"]
            t = pv[cfg]["total"]
            summary["by_part"][pk][cfg] = {
                "correct": c, "total": t,
                "pct": round(100 * c / t, 2) if t else 0.0,
            }

    for sk, sv in sorted(by_sub.items()):
        summary["by_subcategory"][sk] = {}
        for cfg in ["config_A", "inline_filter", "config_D"]:
            c = sv[cfg]["correct"]
            t = sv[cfg]["total"]
            summary["by_subcategory"][sk][cfg] = {
                "correct": c, "total": t,
                "pct": round(100 * c / t, 2) if t else 0.0,
            }

    # ── Save ──────────────────────────────────────────────────────────
    output = {
        "experiment": "inline_stale_check_baseline",
        "description": (
            "Compares naive LLM-in-the-loop staleness filtering "
            "(2 calls: filter+answer) against FSM-based filtering (Config D, "
            "1 call: answer only). Uses Config A retrieved memories as input."
        ),
        "summary": summary,
        "per_case": inline_results,
    }
    with open(OUT_PATH, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to {OUT_PATH}")

    # ── Print table ───────────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("  INLINE STALE-CHECK BASELINE — RESULTS")
    print(f"{'=' * 80}\n")

    acc_a = summary["accuracy"]["config_A"]["pct"]
    acc_i = summary["accuracy"]["inline_filter"]["pct"]
    acc_d = summary["accuracy"]["config_D"]["pct"]

    print(f"  {'Method':<30} {'Accuracy':>10} {'LLM Calls':>12} {'Est. Cost':>12}")
    print(f"  {'-'*64}")
    print(f"  {'Config A (no filter)':<30} {acc_a:>9.2f}% {n:>12} ${cost_a:>10.4f}")
    print(f"  {'Inline LLM filter':<30} {acc_i:>9.2f}% {2*n:>12} ${cost_inline:>10.4f}")
    print(f"  {'Config D (FSM filter)':<30} {acc_d:>9.2f}% {n:>12} ${cost_d:>10.4f}")
    print()

    delta_i_vs_d = acc_i - acc_d
    cost_ratio = cost_inline / cost_d if cost_d > 0 else float('inf')
    print(f"  Inline vs Config D:")
    print(f"    Accuracy delta:   {delta_i_vs_d:+.2f} pp")
    print(f"    Cost multiplier:  {cost_ratio:.1f}x")
    print(f"    Avg memories kept by filter: {avg_kept:.1f} / {len(cfg_a_retrieved_ids)}")
    print()

    # ── Per-part breakdown ────────────────────────────────────────────
    print(f"  {'Part':<25} {'A%':>8} {'Inline%':>10} {'D%':>8}  {'n':>5}")
    print(f"  {'-'*56}")
    for pk in ["Part_A", "Part_B", "Part_C"]:
        if pk not in summary["by_part"]:
            continue
        p = summary["by_part"][pk]
        t = p["config_A"]["total"]
        print(f"  {pk:<25} {p['config_A']['pct']:>7.2f}% {p['inline_filter']['pct']:>9.2f}% "
              f"{p['config_D']['pct']:>7.2f}%  {t:>5}")
    print(f"  {'Overall':<25} {acc_a:>7.2f}% {acc_i:>9.2f}% {acc_d:>7.2f}%  {n:>5}")

    # ── Key subcategories ─────────────────────────────────────────────
    print(f"\n  Key subcategories:")
    print(f"  {'Subcategory':<40} {'A%':>7} {'Inline%':>9} {'D%':>7}  {'n':>4}")
    print(f"  {'-'*68}")
    for sk in sorted(summary["by_subcategory"].keys()):
        s = summary["by_subcategory"][sk]
        t = s["config_A"]["total"]
        if t < 5:
            continue
        print(f"  {sk:<40} {s['config_A']['pct']:>6.1f}% {s['inline_filter']['pct']:>8.1f}% "
              f"{s['config_D']['pct']:>6.1f}%  {t:>4}")

    print(f"\n{'=' * 80}")
    print("  CONCLUSION:")
    if acc_d > acc_i:
        print(f"  FSM (Config D) outperforms inline LLM filter by {acc_d - acc_i:.2f} pp")
        print(f"  while using {cost_ratio:.1f}x FEWER LLM calls at inference time.")
    elif acc_i > acc_d:
        print(f"  Inline LLM filter is +{acc_i - acc_d:.2f} pp more accurate,")
        print(f"  but costs {cost_ratio:.1f}x MORE in LLM calls at inference time.")
    else:
        print(f"  Both methods achieve the same accuracy,")
        print(f"  but FSM uses {cost_ratio:.1f}x fewer LLM calls.")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()
