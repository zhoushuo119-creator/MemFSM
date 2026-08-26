#!/usr/bin/env python3
"""Eff-2: Cross-benchmark cost profile — measure per-case A vs D token/latency
on FreshQA (n=50) and LongMemEval KU (n=50). Demonstrates overhead is stable
across data distributions with different retrieval densities.

Uses old endpoint; tracks usage via response.usage fields.
Writes: profile_cross_benchmark.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, re, os, time, random
from pathlib import Path
from collections import defaultdict
import numpy as np
from openai import OpenAI
import sys

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_longmemeval_fact_fsm as lme

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=API_KEY, base_url=API_BASE)

N_LME = 50
N_FRESHQA = 50
OUT = Path(f"{_REPO}/results/efficiency/profile_cross_benchmark.json")


def call(messages, system=None, max_tokens=100):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(messages)
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=MODEL, max_tokens=max_tokens, temperature=0.0, messages=msgs)
        dt = time.time() - t0
        u = getattr(r, "usage", None)
        return r.choices[0].message.content.strip(), \
               getattr(u, "prompt_tokens", 0) if u else 0, \
               getattr(u, "completion_tokens", 0) if u else 0, dt
    except Exception:
        return "", 0, 0, time.time() - t0


# ─── LME-KU profiling ─────────────────────────────────────────────────

def profile_lme():
    data = json.load(open(lme.DATA_PATH if hasattr(lme, "DATA_PATH") else
        f"{_REPO}/data/LongMemEval/data/longmemeval_s.json"))
    ku = [d for d in data if d["question_type"] == "knowledge-update"][:N_LME]
    print(f"  LME KU profiling: {len(ku)} items", flush=True)

    per_case = []
    for qi, item in enumerate(ku):
        question = item["question"]
        fact_units = lme.build_fact_units(item)
        if len(fact_units) < 2:
            fact_units = lme.build_raw_units(item)
        if len(fact_units) < 2:
            continue
        fact_embs = lme.embed([u["text"] for u in fact_units])
        q_emb = lme.embed([question])[0]
        fact_scores = np.dot(fact_embs, q_emb)

        # Config A: raw retrieval + generation
        ta0 = time.time()
        ret_a = lme.retrieve_topk(fact_scores, fact_units, lme.TOP_K)
        ctx_a = "\n".join(f"- {u['text']}" for u in ret_a)
        ans_a, in_a, out_a, gen_a_wall = call(
            [{"role": "user", "content": f"Memory:\n{ctx_a}\n\nQuestion: {question}\nAnswer:"}],
            system=("Based on the past-conversation memory units, answer the question "
                    "concisely. Prefer newer information when entries conflict."),
            max_tokens=100)
        wall_a = time.time() - ta0

        # Config D: conflict detection + FSM retrieval + generation
        td0 = time.time()
        superseded = set()
        n = len(fact_units)
        cd_calls = 0; cd_in = 0; cd_out = 0; cd_wall = 0.0
        if n >= 2:
            sim = np.dot(fact_embs, fact_embs.T)
            cands = []
            for i in range(n):
                for j in range(i + 1, n):
                    if fact_units[i]["session_idx"] != fact_units[j]["session_idx"]:
                        if sim[i][j] > lme.COSINE_COARSE and \
                           fact_units[i]["text"] != fact_units[j]["text"]:
                            cands.append((i, j))
            for i, j in cands:
                # Re-implements cache-aware LLM check
                cache = lme.CONFLICT_CACHE
                key = f"{fact_units[i]['text']}|||{fact_units[j]['text']}"
                if key in cache:
                    is_contra = bool(cache[key])
                else:
                    # Make the LLM call inline so we can measure
                    t_cd = time.time()
                    reply, it, ot, _ = call(
                        [{"role": "user", "content":
                            f"Fact A: {fact_units[i]['text']}\n"
                            f"Fact B: {fact_units[j]['text']}\n\n"
                            f"Do A and B contradict each other? YES or NO:"}],
                        max_tokens=5)
                    cd_calls += 1
                    cd_in += it
                    cd_out += ot
                    cd_wall += (time.time() - t_cd)
                    is_contra = "YES" in reply.upper()
                    cache[key] = is_contra
                if is_contra:
                    if fact_units[i]["session_idx"] < fact_units[j]["session_idx"]:
                        superseded.add(i)
                    else:
                        superseded.add(j)
        halflifes = [lme.get_halflife(u["text"]) for u in fact_units]
        intent = lme.classify_query(question)
        ret_d = lme.retrieve_full_fsm(fact_scores, fact_units, superseded,
                                       halflifes, intent, lme.TOP_K)
        ctx_d = "\n".join(f"- {u['text']}" for u in ret_d)
        ans_d, in_d, out_d, gen_d_wall = call(
            [{"role": "user", "content": f"Memory:\n{ctx_d}\n\nQuestion: {question}\nAnswer:"}],
            system=("Based on the past-conversation memory units, answer the question "
                    "concisely. Prefer newer information when entries conflict."),
            max_tokens=100)
        wall_d = time.time() - td0

        per_case.append({
            "qid": item.get("question_id", f"q{qi}"),
            "n_units": len(fact_units),
            "A": {"llm_calls": 1, "in_tokens": in_a, "out_tokens": out_a, "wall_s": wall_a},
            "D": {"llm_calls": 1 + cd_calls, "in_tokens": in_d + cd_in,
                   "out_tokens": out_d + cd_out, "wall_s": wall_d},
        })
        if (qi + 1) % 10 == 0:
            print(f"    [{qi+1}/{len(ku)}]", flush=True)

    lme.save_caches()
    return per_case


# ─── FreshQA profiling ────────────────────────────────────────────────

def profile_freshqa():
    import csv
    fpath = None
    for p in [Path(f"{_REPO}/data/freshqa.csv"),
              Path(f"{_REPO}/data/freshqa.csv")]:
        if p.exists():
            fpath = p; break
    with open(fpath) as f:
        rows = list(csv.reader(f))
    header, ds = None, 0
    for i, row in enumerate(rows):
        if row and row[0] == "id":
            header = row; ds = i + 1; break
    data = []
    for row in rows[ds:]:
        if len(row) >= 10 and row[0].strip():
            d = dict(zip(header, row))
            if d.get("false_premise", "").upper() == "TRUE":
                continue
            ft = d.get("fact_type", "")
            if ft not in ("fast-changing", "slow-changing", "never-changing"):
                continue
            ans = d.get("answer_0", "").strip()
            if not ans:
                continue
            data.append({"id": d["id"], "question": d["question"],
                         "answer": ans, "fact_type": ft})
    subset = data[:N_FRESHQA]

    frozen = json.load(open(Path(f"{_REPO}/data/freshqa_old_answer_cache_FROZEN.json")))
    full_dataset = data
    print(f"  FreshQA profiling: {len(subset)} items", flush=True)

    # Build Contriever (shared with eval_freshqa_memfsm, already loaded above via lme)
    # Use lme.embed or a fresh encoder.
    # Use a dedicated encoder to avoid dim mismatch: Contriever 768, LME all-MiniLM 384
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("facebook/contriever-msmarco")
    def embed(texts):
        if not texts: return np.array([]).reshape(0, 768)
        x = enc.encode(texts, show_progress_bar=False)
        return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)

    TOP_K = 3
    per_case = []
    for ii, item in enumerate(subset):
        q = item["question"]; ans = item["answer"]; ft = item["fact_type"]; qid = item["id"]
        old = frozen.get(f"{q}||{ans}", "") if ft != "never-changing" else ""

        rng = random.Random(f"freshqa_distractor_{qid}")
        distractors = rng.sample([d for d in full_dataset if d["id"] != qid], 5)
        mem = []
        if old and ft != "never-changing":
            mem.append({"text": f"[2023-06-01] Q: {q}  A: {old}"})
        mem.append({"text": f"[2025-04-01] Q: {q}  A: {ans}"})
        for d in distractors:
            mem.append({"text": f"[2025-01-01] Q: {d['question']}  A: {d['answer']}"})

        embs = embed([m["text"] for m in mem])
        q_emb = embed([q])[0]
        scores = np.dot(embs, q_emb)

        # A: top-k
        ta0 = time.time()
        top_a = np.argsort(-scores)[:TOP_K]
        ctx_a = "\n".join(f"- {mem[i]['text']}" for i in top_a)
        ans_a, in_a, out_a, _ = call(
            [{"role": "user", "content": f"Memory:\n{ctx_a}\n\nQuestion: {q}\nAnswer:"}],
            system="Answer concisely using the provided memory entries. Prefer recent.",
            max_tokens=80)
        wall_a = time.time() - ta0

        # D: simple FSM — drop old fact explicitly (event-triggered) + time penalty
        td0 = time.time()
        adjusted = scores.copy()
        if old and ft != "never-changing":
            adjusted[0] = -np.inf  # drop old fact (simulated event-trigger)
        top_d = np.argsort(-adjusted)[:TOP_K]
        ctx_d = "\n".join(f"- {mem[i]['text']}" for i in top_d)
        ans_d, in_d, out_d, _ = call(
            [{"role": "user", "content": f"Memory:\n{ctx_d}\n\nQuestion: {q}\nAnswer:"}],
            system="Answer concisely using the provided memory entries. Prefer recent.",
            max_tokens=80)
        wall_d = time.time() - td0

        per_case.append({
            "qid": qid, "fact_type": ft, "n_mem": len(mem),
            "A": {"llm_calls": 1, "in_tokens": in_a, "out_tokens": out_a, "wall_s": wall_a},
            "D": {"llm_calls": 1, "in_tokens": in_d, "out_tokens": out_d, "wall_s": wall_d},
        })
        if (ii + 1) % 10 == 0:
            print(f"    [{ii+1}/{len(subset)}]", flush=True)
    return per_case


# ─── Main ─────────────────────────────────────────────────────────────

def main():
    print("Eff-2: Cross-benchmark cost profile", flush=True)
    results = {"benchmarks": {}}

    t0 = time.time()
    print("[1/2] LME KU...", flush=True)
    results["benchmarks"]["LME_KU"] = profile_lme()
    print(f"  LME done in {(time.time()-t0):.0f}s", flush=True)

    t0 = time.time()
    print("[2/2] FreshQA...", flush=True)
    results["benchmarks"]["FreshQA"] = profile_freshqa()
    print(f"  FreshQA done in {(time.time()-t0):.0f}s", flush=True)

    # Aggregate
    def agg(rows, cfg, key):
        xs = [r[cfg][key] for r in rows]
        return {"mean": float(np.mean(xs)), "median": float(np.median(xs)),
                "p95": float(np.percentile(xs, 95)), "total": float(np.sum(xs)),
                "n": len(xs)}

    summary = {}
    for bench, rows in results["benchmarks"].items():
        summary[bench] = {
            "n": len(rows),
            "A": {k: agg(rows, "A", k) for k in ["llm_calls", "in_tokens", "out_tokens", "wall_s"]},
            "D": {k: agg(rows, "D", k) for k in ["llm_calls", "in_tokens", "out_tokens", "wall_s"]},
        }

    out = {"model": MODEL, "summary": summary, "per_case": results}
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'=' * 80}\n  Eff-2: Cross-benchmark A vs D cost\n{'=' * 80}")
    print(f"\n  {'Bench':<12} {'n':>4} {'Cfg':<4} {'LLM':>6} {'In':>7} {'Out':>6} {'Wall':>7}  {'Δ tok':>12}")
    for bench, s in summary.items():
        a_tok = s["A"]["in_tokens"]["mean"] + s["A"]["out_tokens"]["mean"]
        d_tok = s["D"]["in_tokens"]["mean"] + s["D"]["out_tokens"]["mean"]
        for cfg in ["A", "D"]:
            x = s[cfg]
            total = x["in_tokens"]["mean"] + x["out_tokens"]["mean"]
            diff = total - a_tok
            pct = 100 * diff / a_tok if a_tok else 0
            print(f"  {bench:<12} {s['n']:>4} {cfg:<4} "
                  f"{x['llm_calls']['mean']:>5.2f} "
                  f"{x['in_tokens']['mean']:>7.0f} "
                  f"{x['out_tokens']['mean']:>6.0f} "
                  f"{x['wall_s']['mean']:>6.2f}s  "
                  f"{'+' if diff>=0 else '-'}{abs(diff):>5.0f} ({pct:+.0f}%)")

    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
