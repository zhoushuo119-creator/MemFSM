#!/usr/bin/env python3
"""
lme_ku_ablation_E.py — extend the LongMemEval KU evaluation with D_sup,
D_exp, E_router (and a Claude cross-LLM run for A/D/E_router).

Reuses caches from eval_longmemeval_fact_fsm_perq.py:
  - lme_fact_cache.json           (fact extraction)
  - lme_fact_conflict_cache.json  (LLM conflict checks)
  - lme_fact_halflife_cache.json  (TNR halflife)
  - lme_fact_router_cache.json    (intent router)

For each KU question we recompute fact-level retrieval under:
  D_sup       = supersedure filter only (no TNR)
  D_exp       = TNR (time/halflife) only, no supersedure
  E_router    = D's supersedure+TNR for CURRENT_STATE; raw fact retrieval (B_fact)
                for HISTORICAL.   (Equivalent to D_fact_fsm with router routing.)

We then ALSO regenerate answers with claude on a held subset of configs
(A/D/E_router) so we can measure cross-LLM robustness on a real benchmark.

Output:
  longmemeval_ku_ablation_perq.json   (per-question F1 for each new config)
  lme_ku_ablation_bootstrap.json      (paired bootstrap pairs)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

EVAL_DIR = Path(f"{_REPO}/code/eval")
ADAPTER_DIR = Path(f"{_REPO}/code/spot_check")
LME_RESULTS = Path(f"{_REPO}/results/longmemeval")
ANALYSIS_DIR = Path(f"{_REPO}/code/analysis")
OUT_DIR = Path(f"{_REPO}/results/lme_ku")
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(EVAL_DIR))
sys.path.insert(0, str(ADAPTER_DIR))
sys.path.insert(0, str(ANALYSIS_DIR))

# Reuse the heavy lifters (Contriever, caches, helpers) from the main script.
import eval_longmemeval_fact_fsm_perq as lme  # noqa: E402

# claude calls go through llm_adapter; reuse the llm_adapter wrapper.
from llm_adapter import call as llm_call  # noqa: E402

TOP_K = lme.TOP_K
COSINE_COARSE = lme.COSINE_COARSE


def retrieve_topk(scores, units):
    idx = np.argsort(-scores)[:TOP_K]
    return [units[i] for i in idx]


def retrieve_filtered(scores, units, superseded):
    cands = sorted([(i, scores[i]) for i in range(len(units)) if i not in superseded],
                   key=lambda x: -x[1])
    return [units[i] for i, _ in cands[:TOP_K]]


def retrieve_tnr_only(scores, units, halflifes):
    rescored = []
    for i, u in enumerate(units):
        rescored.append((i, scores[i] * lme.tnr_penalty(u["age_days"], halflifes[i])))
    rescored.sort(key=lambda x: -x[1])
    return [units[i] for i, _ in rescored[:TOP_K]]


def retrieve_full_fsm(scores, units, superseded, halflifes, intent):
    if intent == "HISTORICAL":
        return retrieve_topk(scores, units)
    rescored = []
    for i, u in enumerate(units):
        if i in superseded:
            continue
        rescored.append((i, scores[i] * lme.tnr_penalty(u["age_days"], halflifes[i])))
    rescored.sort(key=lambda x: -x[1])
    return [units[i] for i, _ in rescored[:TOP_K]]


def claude_answer(question, units):
    if not units:
        return "I don't have enough information."
    context = "\n".join(f"- [{u['date']}] {u['text'][:300]}" for u in units)
    try:
        return llm_call(
            "claude",
            [{"role": "user", "content":
              f"Based on these conversation excerpts (with dates), answer concisely.\n"
              f"If information conflicts across dates, prefer the more recent one.\n\n"
              f"Excerpts:\n{context}\n\nQuestion: {question}\nAnswer:"}],
            max_tokens=100, temperature=0.0, timeout=90,
        ).strip()
    except Exception as e:
        print(f"  claude err: {e}", flush=True)
        return ""


def main():
    data_path = None
    for p in [f"{_REPO}/data/longmemeval/longmemeval_oracle.json",
              f"{_REPO}/data/LongMemEval/data/longmemeval_oracle.json",
              f"{_REPO}/data/LongMemEval/data/longmemeval_s.json"]:
        if os.path.exists(p):
            data_path = p
            break
    assert data_path, "LongMemEval data missing"
    print(f"Loading {data_path}", flush=True)
    data = json.load(open(data_path))
    ku_items = [d for d in data if d["question_type"] == "knowledge-update"]
    print(f"  KU items: {len(ku_items)}", flush=True)

    perq = []
    for qi, item in enumerate(ku_items):
        question = item["question"]
        answer = item["answer"]

        raw_units = lme.build_raw_units(item)
        if len(raw_units) < 2:
            continue
        fact_units = lme.build_fact_units(item)
        if len(fact_units) < 2:
            fact_units = raw_units

        q_emb = lme.embed([question])[0]
        fact_embs = lme.embed([u["text"] for u in fact_units])
        fact_scores = np.dot(fact_embs, q_emb)

        # Supersedure (cached)
        superseded = set()
        n = len(fact_units)
        if n >= 2:
            sim = np.dot(fact_embs, fact_embs.T)
            cands = []
            for i in range(n):
                for j in range(i + 1, n):
                    if (fact_units[i]["session_idx"] != fact_units[j]["session_idx"]
                            and sim[i][j] > COSINE_COARSE
                            and fact_units[i]["text"] != fact_units[j]["text"]):
                        cands.append((i, j))
            for i, j in cands:
                if lme.llm_check_conflict(fact_units[i]["text"], fact_units[j]["text"]):
                    if fact_units[i]["session_idx"] < fact_units[j]["session_idx"]:
                        superseded.add(i)
                    else:
                        superseded.add(j)

        halflifes = [lme.get_halflife(u["text"]) for u in fact_units]
        intent = lme.classify_query(question)

        # Retrieval per config
        ret_dsup = retrieve_filtered(fact_scores, fact_units, superseded)
        ret_dexp = retrieve_tnr_only(fact_scores, fact_units, halflifes)
        ret_e    = retrieve_full_fsm(fact_scores, fact_units, superseded, halflifes, intent)
        ret_a    = retrieve_topk(np.dot(lme.embed([u["text"] for u in raw_units]), q_emb), raw_units)
        ret_d    = ret_e if intent == "CURRENT_STATE" else retrieve_topk(fact_scores, fact_units)
        # For D_fact_fsm parity: full FSM ALWAYS, no router fallback to raw
        ret_d_fsm = retrieve_full_fsm(fact_scores, fact_units, superseded, halflifes, "CURRENT_STATE")

        # gpt5 answers (use the existing MODEL via lme.generate_answer)
        ans_dsup = lme.generate_answer(question, ret_dsup)
        ans_dexp = lme.generate_answer(question, ret_dexp)
        ans_e    = lme.generate_answer(question, ret_e)
        # Claude answers for A/D/E
        cl_a    = claude_answer(question, ret_a)
        cl_d    = claude_answer(question, ret_d_fsm)
        cl_e    = claude_answer(question, ret_e)

        f1_dsup = lme.compute_f1(ans_dsup, answer)
        f1_dexp = lme.compute_f1(ans_dexp, answer)
        f1_e    = lme.compute_f1(ans_e, answer)
        f1_cl_a = lme.compute_f1(cl_a, answer)
        f1_cl_d = lme.compute_f1(cl_d, answer)
        f1_cl_e = lme.compute_f1(cl_e, answer)

        perq.append({
            "qid": item.get("question_id", f"q{qi}"),
            "intent": intent,
            "n_superseded": len(superseded),
            "D_sup": float(f1_dsup),
            "D_exp": float(f1_dexp),
            "E_router": float(f1_e),
            "claude_A": float(f1_cl_a),
            "claude_D": float(f1_cl_d),
            "claude_E": float(f1_cl_e),
        })

        if (qi + 1) % 5 == 0:
            print(f"  [{qi+1}/{len(ku_items)}] gpt5 D_sup={np.mean([p['D_sup'] for p in perq])*100:.2f} "
                  f"D_exp={np.mean([p['D_exp'] for p in perq])*100:.2f} "
                  f"E={np.mean([p['E_router'] for p in perq])*100:.2f} "
                  f"claude_A={np.mean([p['claude_A'] for p in perq])*100:.2f} "
                  f"claude_E={np.mean([p['claude_E'] for p in perq])*100:.2f}", flush=True)
            lme.save_caches()
            (OUT_DIR / "longmemeval_ku_ablation_perq.json").write_text(
                json.dumps(perq, indent=2, ensure_ascii=False))

        time.sleep(0.15)

    lme.save_caches()
    out_path = OUT_DIR / "longmemeval_ku_ablation_perq.json"
    out_path.write_text(json.dumps(perq, indent=2, ensure_ascii=False))
    print(f"\nSaved → {out_path}  (n={len(perq)})", flush=True)

    # ────────── Paired bootstrap ──────────
    rng = np.random.default_rng(42)
    base = json.load(open(LME_RESULTS / "longmemeval_fact_fsm_perq_results.json"))
    base_ku = {p["qid"]: p for p in base["per_question"] if p["question_type"] == "knowledge-update"}

    # Align: only qids in BOTH
    rows = []
    for r in perq:
        if r["qid"] in base_ku:
            b = base_ku[r["qid"]]
            rows.append({**r,
                         "A_raw": b["A_raw"], "B_fact": b["B_fact"],
                         "C_fact_ts": b["C_fact_ts"], "D_fact_fsm": b["D_fact_fsm"]})
    print(f"  aligned: {len(rows)}", flush=True)

    def boot(xs, ys):
        xs = np.asarray(xs); ys = np.asarray(ys)
        n = len(xs)
        idx = rng.integers(0, n, size=(10000, n))
        diffs = ys[idx].mean(axis=1) - xs[idx].mean(axis=1)
        lo, hi = np.quantile(diffs, [0.025, 0.975])
        point = float((ys - xs).mean())
        if point > 0:
            p = float((diffs <= 0).mean()) * 2
        elif point < 0:
            p = float((diffs >= 0).mean()) * 2
        else:
            p = 1.0
        return {"point_pp": point*100, "ci_lo_pp": float(lo)*100, "ci_hi_pp": float(hi)*100,
                "n": int(n), "p_2s": min(p, 1.0)}

    pairs = [
        ("D_sup", "A_raw"), ("D_exp", "A_raw"), ("E_router", "A_raw"),
        ("E_router", "D_fact_fsm"), ("D_sup", "D_fact_fsm"), ("D_exp", "D_fact_fsm"),
        ("claude_E", "claude_A"), ("claude_E", "claude_D"),
        ("claude_A", "A_raw"),  # cross-LLM
    ]
    boot_out = {}
    print("\n=== LME KU ablation paired bootstrap (n=", len(rows), ", seed=42) ===", flush=True)
    print(f"  {'pair':28s} {'Δpp':>8s} {'95% CI':>22s} {'p':>8s}")
    for ys_cfg, xs_cfg in pairs:
        ys = [r[ys_cfg] for r in rows]
        xs = [r[xs_cfg] for r in rows]
        res = boot(xs, ys)
        boot_out[f"{ys_cfg}-{xs_cfg}"] = res
        ci = f"[{res['ci_lo_pp']:+5.2f}, {res['ci_hi_pp']:+5.2f}]"
        print(f"  {ys_cfg+' vs '+xs_cfg:28s} {res['point_pp']:+7.2f} {ci:>22s} {res['p_2s']:7.4f}")

    (OUT_DIR / "lme_ku_ablation_bootstrap.json").write_text(
        json.dumps({"n": len(rows), "n_boot": 10000, "seed": 42, "pairs": boot_out},
                   indent=2, ensure_ascii=False))
    print(f"\nSaved → {OUT_DIR/'lme_ku_ablation_bootstrap.json'}")


if __name__ == "__main__":
    main()
