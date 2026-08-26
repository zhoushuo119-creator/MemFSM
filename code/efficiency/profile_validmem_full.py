#!/usr/bin/env python3
"""Eff-1: full-config cost profile on ValidMem.

Profiles A/B/C/D (retrieval + generation) on 100 stratified ValidMem cases,
decomposing cost into (retrieval, conflict_detection, generation). Uses old
endpoint for reproducibility.

Writes: profile_validmem_full.json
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
import eval_validmem as em

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
client = OpenAI(api_key=API_KEY, base_url=API_BASE)

STRATUM = {"A": 30, "B": 40, "C": 30}
IRRELEVANT_NOISE_K = 15
OUT = Path(f"{_REPO}/results/efficiency/profile_validmem_full.json")


def call(messages, system=None, max_tokens=80, temperature=0.0):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.extend(messages)
    t0 = time.time()
    try:
        r = client.chat.completions.create(
            model=MODEL, max_tokens=max_tokens, temperature=temperature, messages=msgs)
        dt = time.time() - t0
        u = getattr(r, "usage", None)
        return r.choices[0].message.content.strip(), \
               getattr(u, "prompt_tokens", 0) if u else 0, \
               getattr(u, "completion_tokens", 0) if u else 0, dt
    except Exception:
        return "", 0, 0, time.time() - t0


def conflict_detect_measured(mems, embs, threshold=em.COSINE_THRESHOLD):
    stats = {"candidates": 0, "llm_calls": 0, "in_tokens": 0, "out_tokens": 0,
             "wall_s": 0.0, "cache_hits": 0}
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
    stats["candidates"] = len(candidates)
    cache = em.load_cache(em.SHARED_CACHE)
    for i, j in candidates:
        key = f"{mems[i]['description']}|||{mems[j]['description']}"
        if key in cache:
            stats["cache_hits"] += 1
            is_contra = bool(cache[key])
        else:
            prompt = (f"Fact A: {mems[i]['description']}\nFact B: {mems[j]['description']}\n\n"
                      f"Do A and B contradict each other? Reply only YES or NO.")
            reply, it, ot, dt = call([{"role": "user", "content": prompt}],
                                      max_tokens=5, temperature=0.0)
            stats["llm_calls"] += 1
            stats["in_tokens"] += it
            stats["out_tokens"] += ot
            stats["wall_s"] += dt
            is_contra = "YES" in reply.upper()
            cache[key] = is_contra
        if is_contra:
            older = i if int(mems[i].get("created_day", 0)) < int(mems[j].get("created_day", 0)) else j
            superseded.add(older)
    em.save_cache(cache, em.SHARED_CACHE)
    return superseded, stats


def main():
    data = json.load(open(em.DATA_FILE))
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    by_part = defaultdict(list)
    for c in data["cases"]:
        by_part[c["part"]].append(c)
    rng = random.Random(42)
    cases = []
    for part, n in STRATUM.items():
        cases.extend(rng.sample(by_part[part], min(n, len(by_part[part]))))
    all_mem_ids = list(memories_by_id.keys())
    print(f"Eff-1: ValidMem full-config profile, {len(cases)} cases", flush=True)

    per_case = []
    global_rng = random.Random(42)
    for ci, case in enumerate(cases):
        cd = int(case["current_day"])
        query = case["query"]
        gt = set(case.get("ground_truth", []))
        sup_dc = set(case.get("superseded_decoys", []))
        exp_dc = set(case.get("expired_decoys", []))
        irr_dc = set(case.get("irrelevant_decoys", []))
        pool = set(gt | sup_dc | exp_dc | irr_dc)
        others = [m for m in all_mem_ids if m not in pool]
        global_rng.shuffle(others)
        pool |= set(others[:IRRELEVANT_NOISE_K])
        mems = [memories_by_id[m] for m in pool if m in memories_by_id]
        descs = [m["description"] for m in mems]

        # Shared embedding
        t0 = time.time()
        embs = em.encode(descs)
        q_emb = em.encode([query])[0]
        emb_wall = time.time() - t0

        # Conflict detection (shared by C/D, but cheap for B and zero for A)
        t0 = time.time()
        superseded, cd_stats = conflict_detect_measured(mems, embs)
        cd_wall = time.time() - t0

        row = {"id": case["id"], "part": case["part"],
               "n_memories": len(mems),
               "embed_wall_s": emb_wall,
               "conflict_detect": cd_stats,
               "configs": {}}

        for cfg in "ABCD":
            # Retrieval (no LLM)
            t0 = time.time()
            if cfg in "AB":
                # A/B don't use superseded
                idxs = em.retrieve(mems, embs, q_emb, cd, cfg, set())
            else:
                idxs = em.retrieve(mems, embs, q_emb, cd, cfg, superseded)
            retrieval_wall = time.time() - t0
            ctx = "\n".join(f"- {descs[i]}" for i in idxs)

            # Generation
            ans, it, ot, gen_wall = call(
                [{"role": "user", "content": f"Memory facts:\n{ctx}\n\nQuestion: {query}\nAnswer:"}],
                system=("Answer the user's question using the provided memory facts. "
                        "If facts conflict, prefer the newer one. If no fact applies or "
                        "the relevant info is expired/outdated, say so concisely. Keep the answer short."),
                max_tokens=80)
            row["configs"][cfg] = {
                "retrieval_wall_s": retrieval_wall,
                "gen_wall_s": gen_wall,
                "gen_in_tokens": it,
                "gen_out_tokens": ot,
            }

        per_case.append(row)
        if (ci + 1) % 10 == 0:
            print(f"  [{ci+1}/{len(cases)}]", flush=True)

    # Aggregate
    def agg(xs):
        arr = np.asarray(xs, dtype=np.float64)
        return {"mean": float(arr.mean()), "median": float(np.median(arr)),
                "p95": float(np.percentile(arr, 95)),
                "total": float(arr.sum()), "n": len(arr)}

    summary = {
        "n_cases": len(per_case),
        "embed_wall_s": agg([p["embed_wall_s"] for p in per_case]),
        "conflict_detect_candidates": agg([p["conflict_detect"]["candidates"] for p in per_case]),
        "conflict_detect_llm_calls": agg([p["conflict_detect"]["llm_calls"] for p in per_case]),
        "conflict_detect_cache_hits": agg([p["conflict_detect"]["cache_hits"] for p in per_case]),
        "conflict_detect_wall_s": agg([p["conflict_detect"]["wall_s"] for p in per_case]),
        "conflict_detect_in_tokens": agg([p["conflict_detect"]["in_tokens"] for p in per_case]),
        "conflict_detect_out_tokens": agg([p["conflict_detect"]["out_tokens"] for p in per_case]),
        "per_config": {},
    }
    for cfg in "ABCD":
        cd_needed = (cfg in "CD")
        cost_calls = [1 + (p["conflict_detect"]["llm_calls"] if cd_needed else 0) for p in per_case]
        cost_in = [p["configs"][cfg]["gen_in_tokens"] + (p["conflict_detect"]["in_tokens"] if cd_needed else 0)
                   for p in per_case]
        cost_out = [p["configs"][cfg]["gen_out_tokens"] + (p["conflict_detect"]["out_tokens"] if cd_needed else 0)
                    for p in per_case]
        cost_wall = [p["configs"][cfg]["retrieval_wall_s"] + p["configs"][cfg]["gen_wall_s"] +
                     (p["conflict_detect"]["wall_s"] if cd_needed else 0) for p in per_case]
        summary["per_config"][cfg] = {
            "llm_calls": agg(cost_calls),
            "in_tokens": agg(cost_in),
            "out_tokens": agg(cost_out),
            "total_tokens": agg([i + o for i, o in zip(cost_in, cost_out)]),
            "wall_s": agg(cost_wall),
        }

    out = {"benchmark": "ValidMem", "model": MODEL,
           "summary": summary, "per_case": per_case}
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'=' * 84}\n  Eff-1: ValidMem full-config cost  (n={len(per_case)})\n{'=' * 84}")
    print(f"\n  {'Config':<7} {'LLM/case':>9} {'tokens':>9} {'wall':>8}  {'Δ vs A':>12}")
    a_tok = summary["per_config"]["A"]["total_tokens"]["mean"]
    a_wall = summary["per_config"]["A"]["wall_s"]["mean"]
    for cfg in "ABCD":
        s = summary["per_config"][cfg]
        dt = s["total_tokens"]["mean"] - a_tok
        dw = s["wall_s"]["mean"] - a_wall
        pct_t = 100 * dt / a_tok if a_tok else 0
        pct_w = 100 * dw / a_wall if a_wall else 0
        print(f"  {cfg:<7} "
              f"{s['llm_calls']['mean']:>8.2f} "
              f"{s['total_tokens']['mean']:>8.0f} "
              f"{s['wall_s']['mean']:>6.2f}s  "
              f"{'+' if dt>=0 else '-'}{abs(dt):>5.0f} tok ({pct_t:+.0f}%), "
              f"{'+' if dw>=0 else '-'}{abs(dw):.2f}s ({pct_w:+.0f}%)")

    cd = summary
    total_cand = cd["conflict_detect_candidates"]["total"]
    total_llm = cd["conflict_detect_llm_calls"]["total"]
    total_hits = cd["conflict_detect_cache_hits"]["total"]
    hit_rate = total_hits / max(1, total_hits + total_llm) * 100
    print(f"\n  Conflict detection amortization (over {len(per_case)} cases):")
    print(f"    total candidates: {int(total_cand)}")
    print(f"    total LLM calls:  {int(total_llm)}")
    print(f"    total cache hits: {int(total_hits)}  (hit rate = {hit_rate:.1f}%)")
    print(f"    mean calls/case:  {total_llm / len(per_case):.2f}")

    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
