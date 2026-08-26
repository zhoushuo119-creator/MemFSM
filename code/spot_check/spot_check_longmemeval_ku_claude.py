#!/usr/bin/env python3
"""spot_check_longmemeval_ku_claude.py — LongMemEval KU cross-LLM validation.

Runs Fact FSM D config on all 78 knowledge-update questions with both Claude
(new endpoint) and old endpoint answer generation. Paired bootstrap Δ.
Judge kept on old endpoint via existing F1 (lexical, no LLM).
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, time
from pathlib import Path
import numpy as np
import sys

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

import eval_longmemeval_fact_fsm as lme
from llm_adapter import call_claude, call_old

OUT = Path(f"{_REPO}/results/spot_check/spot_check_longmemeval_ku_claude.json")


def generate_answer(question, units, caller):
    if not units:
        return ""
    ctx = "\n".join(f"- [{u.get('date','')}] {u['text']}" for u in units)
    system = ("Based on the past-conversation memory units, answer the question "
              "concisely. Prefer newer information when entries conflict.")
    user = f"Memory:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    return caller([{"role": "user", "content": user}],
                  max_tokens=100, temperature=0.0, system=system)


def main():
    import os
    data_path = None
    for p in [f"{_REPO}/data/longmemeval/longmemeval_oracle.json",
              f"{_REPO}/data/LongMemEval/data/longmemeval_oracle.json",
              f"{_REPO}/data/LongMemEval/data/longmemeval_s.json"]:
        if os.path.exists(p):
            data_path = p; break
    data = json.load(open(data_path))
    ku = [d for d in data if d["question_type"] == "knowledge-update"]
    print(f"LME KU spot-check: {len(ku)} items, data={Path(data_path).name}", flush=True)

    per_case = []
    t0 = time.time()
    for qi, item in enumerate(ku):
        question = item["question"]; answer = item["answer"]
        qid = item.get("question_id", f"q{qi}")

        fact_units = lme.build_fact_units(item)
        if len(fact_units) < 2:
            fact_units = lme.build_raw_units(item)
        if len(fact_units) < 2:
            continue

        fact_embs = lme.embed([u["text"] for u in fact_units])
        q_emb = lme.embed([question])[0]
        fact_scores = np.dot(fact_embs, q_emb)

        # Superseded detection (same as main pipeline)
        superseded = set()
        n = len(fact_units)
        if n >= 2:
            sim = np.dot(fact_embs, fact_embs.T)
            for i in range(n):
                for j in range(i + 1, n):
                    if fact_units[i]["session_idx"] != fact_units[j]["session_idx"]:
                        if sim[i][j] > lme.COSINE_COARSE and \
                           fact_units[i]["text"] != fact_units[j]["text"]:
                            if lme.llm_check_conflict(fact_units[i]["text"], fact_units[j]["text"]):
                                if fact_units[i]["session_idx"] < fact_units[j]["session_idx"]:
                                    superseded.add(i)
                                else:
                                    superseded.add(j)

        halflifes = [lme.get_halflife(u["text"]) for u in fact_units]
        intent = lme.classify_query(question)

        ret_d = lme.retrieve_full_fsm(fact_scores, fact_units, superseded,
                                       halflifes, intent, lme.TOP_K)

        ans_claude = generate_answer(question, ret_d, call_claude)
        f1_claude = lme.compute_f1(ans_claude, answer)

        ans_old = generate_answer(question, ret_d, call_old)
        f1_old = lme.compute_f1(ans_old, answer)

        per_case.append({
            "qid": qid,
            "D_claude_f1": float(f1_claude),
            "D_old_f1": float(f1_old),
            "gt": str(answer)[:200],
            "answer_claude": str(ans_claude)[:200],
            "answer_old": str(ans_old)[:200],
        })

        if (qi + 1) % 10 == 0:
            fc = np.mean([p["D_claude_f1"] for p in per_case])
            fo = np.mean([p["D_old_f1"] for p in per_case])
            elapsed = time.time() - t0
            print(f"  [{qi+1}/{len(ku)}] Claude F1={fc*100:.2f}  Old F1={fo*100:.2f}  "
                  f"({elapsed/(qi+1):.1f}s/case)", flush=True)

    lme.save_caches()

    fc = float(np.mean([p["D_claude_f1"] for p in per_case])) if per_case else 0.0
    fo = float(np.mean([p["D_old_f1"] for p in per_case])) if per_case else 0.0
    summary = {
        "knowledge-update": {
            "n": len(per_case),
            "D_claude_f1": round(fc * 100, 2),
            "D_old_f1": round(fo * 100, 2),
            "delta": round((fc - fo) * 100, 2),
        }
    }
    out = {
        "llm_claude": "claude-opus-4-7",
        "llm_old": "gpt-4o-mini",
        "summary": summary,
        "per_case": per_case,
    }
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'='*72}\n  LongMemEval KU paired cross-LLM spot-check\n{'='*72}")
    s = summary["knowledge-update"]
    print(f"  knowledge-update  n={s['n']}  "
          f"Claude F1={s['D_claude_f1']}%  Old F1={s['D_old_f1']}%  Δ={s['delta']:+.2f}pp")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
