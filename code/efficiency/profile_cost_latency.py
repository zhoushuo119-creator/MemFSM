#!/usr/bin/env python3
"""profile_cost_latency.py — measure per-case token usage + wall-clock for
MemFSM A (baseline: raw retrieval + LLM answer) vs D (full FSM) on a
representative 30-case subset of ValidMem.

Output: profile_cost_latency.json with per-case LLM call counts, input/output
token totals, and wall-clock seconds for each config. Summarized as means.

Uses the old endpoint (OpenAI chat.completions) and captures response.usage.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, random, re, os, time
from pathlib import Path
from collections import defaultdict
import numpy as np
from openai import OpenAI
import sys

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_validmem as em

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=API_KEY, base_url=API_BASE)

N_PROFILE = 30
IRRELEVANT_NOISE_K = 15
OUT = Path(f"{_REPO}/results/efficiency/profile_cost_latency.json")


def call_and_measure(messages, system=None, max_tokens=80, temperature=0.0):
    """Call LLM and return (reply, input_tokens, output_tokens, wall_s)."""
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(messages)
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=MODEL, max_tokens=max_tokens, temperature=temperature, messages=msgs)
        dt = time.time() - t0
        usage = getattr(r, "usage", None)
        in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
        return r.choices[0].message.content.strip(), in_tok, out_tok, dt
    except Exception as e:
        return "", 0, 0, time.time() - t0


def detect_conflicts_profiled(mems, embs, threshold):
    """Conflict detection with per-call tracking. Returns (superseded, calls_stats)."""
    stats = {"n_candidates": 0, "n_llm_calls": 0, "in_tokens": 0, "out_tokens": 0, "wall_s": 0.0}
    superseded = set()
    if len(mems) < 2:
        return superseded, stats
    entities = []
    for m in mems:
        ce = m.get("conflict_entity")
        entities.append(str(ce).lower().strip() if ce else em.extract_entity_regex(m["description"]))
    groups = defaultdict(list)
    for i, e in enumerate(entities):
        groups[e].append(i)
    candidates = []
    for e, idxs in groups.items():
        if len(idxs) < 2:
            continue
        subE = embs[idxs]
        sim = np.dot(subE, subE.T)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if sim[a][b] > threshold and mems[idxs[a]]["description"] != mems[idxs[b]]["description"]:
                    candidates.append((idxs[a], idxs[b]))
    stats["n_candidates"] = len(candidates)
    for i, j in candidates:
        # LLM contradiction check
        prompt = (f"Fact A: {mems[i]['description']}\nFact B: {mems[j]['description']}\n\n"
                  f"Do A and B contradict each other? Reply only YES or NO.")
        reply, it, ot, dt = call_and_measure(
            [{"role": "user", "content": prompt}],
            max_tokens=5, temperature=0.0)
        stats["n_llm_calls"] += 1
        stats["in_tokens"] += it
        stats["out_tokens"] += ot
        stats["wall_s"] += dt
        if "YES" in reply.upper():
            older = i if int(mems[i].get("created_day", 0)) < int(mems[j].get("created_day", 0)) else j
            superseded.add(older)
    return superseded, stats


def main():
    random.seed(42)
    data = json.load(open(em.DATA_FILE))
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"][:N_PROFILE]
    all_mem_ids = list(memories_by_id.keys())
    print(f"Profiling on first {len(cases)} ValidMem cases", flush=True)

    per_case = []
    for ci, case in enumerate(cases):
        part = case["part"]
        cd = int(case["current_day"])
        query = case["query"]
        gt = set(case.get("ground_truth", []))
        sup_dc = set(case.get("superseded_decoys", []))
        exp_dc = set(case.get("expired_decoys", []))
        irr_dc = set(case.get("irrelevant_decoys", []))

        pool = set(gt | sup_dc | exp_dc | irr_dc)
        others = [m for m in all_mem_ids if m not in pool]
        random.shuffle(others)
        pool |= set(others[:IRRELEVANT_NOISE_K])

        mems = [memories_by_id[mid] for mid in pool if mid in memories_by_id]
        descs = [m["description"] for m in mems]
        embs = em.encode(descs)
        q_emb = em.encode([query])[0]

        # Config A: raw retrieval top-10 + answer gen
        ta0 = time.time()
        idxs_a = em.retrieve(mems, embs, q_emb, cd, "A", set())
        ctx_a = "\n".join(f"- {descs[i]}" for i in idxs_a)
        ans_a, in_a, out_a, dt_a = call_and_measure(
            [{"role": "user", "content": f"Memory facts:\n{ctx_a}\n\nQuestion: {query}\nAnswer:"}],
            system=("Answer the user's question using the provided memory facts. "
                    "If facts conflict, prefer the newer one. If no fact applies or "
                    "the relevant info is expired/outdated, say so concisely. Keep the answer short."),
            max_tokens=80)
        total_a_wall = time.time() - ta0
        # A stats: 1 LLM call for answer
        cost_a = {"n_llm_calls": 1, "in_tokens": in_a, "out_tokens": out_a,
                  "wall_s": total_a_wall}

        # Config D: superseded detection + TNR + answer gen
        td0 = time.time()
        superseded, conflict_stats = detect_conflicts_profiled(mems, embs, em.COSINE_THRESHOLD)
        idxs_d = em.retrieve(mems, embs, q_emb, cd, "D", superseded)
        ctx_d = "\n".join(f"- {descs[i]}" for i in idxs_d)
        ans_d, in_d, out_d, dt_d = call_and_measure(
            [{"role": "user", "content": f"Memory facts:\n{ctx_d}\n\nQuestion: {query}\nAnswer:"}],
            system=("Answer the user's question using the provided memory facts. "
                    "If facts conflict, prefer the newer one. If no fact applies or "
                    "the relevant info is expired/outdated, say so concisely. Keep the answer short."),
            max_tokens=80)
        total_d_wall = time.time() - td0
        cost_d = {
            "n_llm_calls": 1 + conflict_stats["n_llm_calls"],  # answer + conflict checks
            "n_conflict_candidates": conflict_stats["n_candidates"],
            "in_tokens": in_d + conflict_stats["in_tokens"],
            "out_tokens": out_d + conflict_stats["out_tokens"],
            "wall_s": total_d_wall,
        }

        per_case.append({"id": case["id"], "part": part, "A": cost_a, "D": cost_d})
        if (ci + 1) % 5 == 0:
            ma = np.mean([p["A"]["in_tokens"] + p["A"]["out_tokens"] for p in per_case])
            md = np.mean([p["D"]["in_tokens"] + p["D"]["out_tokens"] for p in per_case])
            wa = np.mean([p["A"]["wall_s"] for p in per_case])
            wd = np.mean([p["D"]["wall_s"] for p in per_case])
            print(f"  [{ci+1}/{len(cases)}] A: {ma:.0f} tok/{wa:.2f}s  "
                  f"D: {md:.0f} tok/{wd:.2f}s", flush=True)

    # Aggregate
    def agg(lst, key, sub):
        xs = [p[key][sub] for p in lst]
        return {"mean": float(np.mean(xs)),
                "median": float(np.median(xs)),
                "p95": float(np.percentile(xs, 95)),
                "total": float(np.sum(xs))}

    summary = {}
    for cfg in ["A", "D"]:
        summary[cfg] = {
            "n_llm_calls": agg(per_case, cfg, "n_llm_calls"),
            "in_tokens": agg(per_case, cfg, "in_tokens"),
            "out_tokens": agg(per_case, cfg, "out_tokens"),
            "wall_s": agg(per_case, cfg, "wall_s"),
        }
    # Overhead of D vs A
    overhead_tok = summary["D"]["in_tokens"]["mean"] + summary["D"]["out_tokens"]["mean"] - \
                   summary["A"]["in_tokens"]["mean"] - summary["A"]["out_tokens"]["mean"]
    overhead_wall = summary["D"]["wall_s"]["mean"] - summary["A"]["wall_s"]["mean"]
    summary["overhead_D_vs_A"] = {
        "tokens_per_case": overhead_tok,
        "wall_s_per_case": overhead_wall,
        "tokens_pct": overhead_tok / max(summary["A"]["in_tokens"]["mean"] +
                                         summary["A"]["out_tokens"]["mean"], 1) * 100,
        "wall_pct": overhead_wall / max(summary["A"]["wall_s"]["mean"], 1e-6) * 100,
    }

    out = {
        "benchmark": "ValidMem",
        "model": MODEL,
        "n_cases": len(per_case),
        "summary": summary,
        "per_case": per_case,
    }
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'='*72}\n  Cost/latency profile (ValidMem, n={len(per_case)})\n{'='*72}")
    print(f"  {'Config':<6} {'LLM calls':>10} {'In tok':>9} {'Out tok':>8} {'Wall':>7}")
    for cfg in ["A", "D"]:
        s = summary[cfg]
        print(f"  {cfg:<6} "
              f"{s['n_llm_calls']['mean']:>10.2f} "
              f"{s['in_tokens']['mean']:>9.0f} "
              f"{s['out_tokens']['mean']:>8.0f} "
              f"{s['wall_s']['mean']:>6.2f}s")
    oh = summary["overhead_D_vs_A"]
    print(f"\n  D vs A overhead: +{oh['tokens_per_case']:.0f} tok/case "
          f"(+{oh['tokens_pct']:.1f}%), +{oh['wall_s_per_case']:.2f}s/case "
          f"(+{oh['wall_pct']:.1f}%)")
    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
