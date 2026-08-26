#!/usr/bin/env python3
"""
Baselines on ValidMem v1.
  - BM25: pure BM25 top-10 retrieval (no filters).
  - Mem0: mem0ai stores per-case memories; its search returns top-10.
  - BM25+Full: BM25 retrieval + two-stage conflict filter + type-aware + expired filter.

Contriever RAG (config A) and Full MemFSM (config D) reuse prior eval results.
Shares judge cache with eval_validmem.py.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import os
import json
import re
import sys
import time
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from openai import OpenAI

sys.path.insert(0, f"{_REPO}/code/eval")
import eval_validmem as em  # reuse judge_correct, generate_answer, is_expired, type_aware_score, detect_conflicts, load_judge_cache, save_judge_cache

from mem0 import Memory

EVAL_API_KEY = os.environ.get("LLM_API_KEY", "")
EVAL_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
EVAL_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem_preqc.json")
RESULTS_DIR = Path(f"{_REPO}/results")
RESULT_FILE = RESULTS_DIR / "validmem_baselines.json"
PRIOR_EVAL = RESULTS_DIR / "validmem_eval.json"

TOP_K = 10
COSINE_THRESHOLD = 0.70
IRRELEVANT_NOISE_K = 15

random.seed(42)
encoder = SentenceTransformer("facebook/contriever-msmarco")

MEM0_CONFIG = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": EVAL_MODEL,
            "api_key": EVAL_API_KEY,
            "openai_base_url": EVAL_BASE_URL,
        },
    },
    "embedder": {
        "provider": "huggingface",
        "config": {"model": "facebook/contriever-msmarco"},
    },
    "vector_store": {
        "provider": "qdrant",
        "config": {"collection_name": "mb_eval", "on_disk": False, "embedding_model_dims": 768},
    },
}


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def encode(texts):
    embs = encoder.encode(texts, batch_size=128, show_progress_bar=False, normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)


def retrieve_bm25(bm25, q_tokens, superseded=None, mems=None, current_day=None,
                  use_type_aware=False, use_expired=False, top_k=TOP_K):
    scores = np.array(bm25.get_scores(q_tokens), dtype=np.float32)
    if use_type_aware and mems is not None:
        scores = np.array([em.type_aware_score(scores[i], mems[i], current_day)
                           for i in range(len(mems))])
    excluded = set()
    if superseded:
        excluded |= set(int(i) for i in superseded)
    if use_expired and mems is not None:
        for i, m in enumerate(mems):
            if em.is_expired(m, current_day):
                excluded.add(i)
    order = np.argsort(-scores)
    out = []
    for i in order:
        if int(i) in excluded:
            continue
        out.append(int(i))
        if len(out) >= top_k:
            break
    return out


def retrieve_mem0(mem0_client, user_id, query, mem_id_by_m0id, top_k=TOP_K):
    try:
        res = mem0_client.search(query=query, filters={"user_id": user_id}, limit=top_k * 2)
    except TypeError:
        res = mem0_client.search(query, user_id=user_id, limit=top_k * 2)
    hits = res.get("results", res) if isinstance(res, dict) else res
    out_idxs = []
    out_texts = []
    seen = set()
    for h in hits:
        if isinstance(h, dict):
            m0id = h.get("id")
            text = h.get("memory") or h.get("text")
        else:
            continue
        if not text:
            continue
        idx = mem_id_by_m0id.get(m0id)
        if idx is None or idx in seen:
            # fall back to text-as-content (Mem0 may have transformed text)
            out_texts.append(text)
            continue
        seen.add(idx)
        out_idxs.append(idx)
        out_texts.append(text)
        if len(out_texts) >= top_k:
            break
    return out_idxs, out_texts[:top_k]


def populate_mem0(mem0_client, user_id, mems):
    """Add all memories for this case as raw facts (infer=False).
    Returns map from Mem0-returned ids to our pool index.
    """
    mem_id_by_m0id = {}
    for idx, m in enumerate(mems):
        try:
            r = mem0_client.add(m["description"], user_id=user_id, infer=False)
        except TypeError:
            r = mem0_client.add([{"role": "user", "content": m["description"]}], user_id=user_id, infer=False)
        for entry in r.get("results", []):
            mid = entry.get("id")
            if mid:
                mem_id_by_m0id[mid] = idx
    return mem_id_by_m0id


def reset_mem0(mem0_client, user_id):
    try:
        mem0_client.delete_all(user_id=user_id)
    except Exception:
        pass


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    all_mem_ids = list(memories_by_id.keys())
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} cases")

    # Initialize Mem0
    print("Initializing Mem0...")
    mem0_client = Memory.from_config(MEM0_CONFIG)

    configs = ["BM25", "Mem0", "BM25+Full"]

    totals = {
        "A": {"n": 0, "correct": {c: 0 for c in configs}, "gt_no_sup": {c: 0 for c in configs}},
        "B": {"n": 0, "correct": {c: 0 for c in configs}, "gt_no_exp": {c: 0 for c in configs}},
        "C": {"n": 0, "correct": {c: 0 for c in configs}},
        "ALL": {"n": 0, "correct": {c: 0 for c in configs}},
    }
    per_case = []

    for ci, case in enumerate(cases):
        part = case["part"]
        cd = int(case["current_day"])
        query = case["query"]
        expected = case["expected_answer"]
        gt = set(case.get("ground_truth", []))
        sup_dc = set(case.get("superseded_decoys", []))
        exp_dc = set(case.get("expired_decoys", []))
        irr_dc = set(case.get("irrelevant_decoys", []))

        pool = set(gt | sup_dc | exp_dc | irr_dc)
        others = [m for m in all_mem_ids if m not in pool]
        random.shuffle(others)
        pool |= set(others[:IRRELEVANT_NOISE_K])

        mems, mem_ids = [], []
        for mid in pool:
            if mid in memories_by_id:
                mems.append(memories_by_id[mid])
                mem_ids.append(mid)
        if not mems:
            continue

        descs = [m["description"] for m in mems]
        tokenized = [tokenize(d) for d in descs]
        bm25 = BM25Okapi(tokenized)
        q_tokens = tokenize(query)

        embs = encode(descs)
        q_emb = encode([query])[0]

        result = {"id": case["id"], "part": part, "subcategory": case.get("subcategory", ""),
                  "configs": {}}

        # 1) BM25 baseline
        idxs_bm25 = retrieve_bm25(bm25, q_tokens)
        retrieved_bm25 = [mem_ids[i] for i in idxs_bm25]
        ctx_bm25 = [descs[i] for i in idxs_bm25]
        ans_bm25 = em.generate_answer(ctx_bm25, query)
        ok_bm25, kw_bm25 = em.judge_correct(ans_bm25, expected, case.get("wrong_answers", []), case)
        result["configs"]["BM25"] = {"answer": ans_bm25, "correct": ok_bm25,
                                      "keyword": kw_bm25, "retrieved": retrieved_bm25}
        time.sleep(0.05)

        # 2) Mem0: populate then search
        user_id = f"case_{case['id']}"
        reset_mem0(mem0_client, user_id)
        mem_id_by_m0id = populate_mem0(mem0_client, user_id, mems)
        idxs_mem0, ctx_mem0 = retrieve_mem0(mem0_client, user_id, query, mem_id_by_m0id)
        retrieved_mem0 = [mem_ids[i] for i in idxs_mem0 if i < len(mem_ids)]
        ans_mem0 = em.generate_answer(ctx_mem0, query)
        ok_mem0, kw_mem0 = em.judge_correct(ans_mem0, expected, case.get("wrong_answers", []), case)
        result["configs"]["Mem0"] = {"answer": ans_mem0, "correct": ok_mem0,
                                      "keyword": kw_mem0, "retrieved": retrieved_mem0}
        time.sleep(0.05)

        # 3) BM25 + Full MemFSM: conflict filter + type-aware + expired
        superseded_local = em.detect_conflicts(mems, embs, em.SHARED_CACHE)
        idxs_full = retrieve_bm25(bm25, q_tokens, superseded=superseded_local,
                                  mems=mems, current_day=cd,
                                  use_type_aware=True, use_expired=True)
        retrieved_full = [mem_ids[i] for i in idxs_full]
        ctx_full = [descs[i] for i in idxs_full]
        ans_full = em.generate_answer(ctx_full, query)
        ok_full, kw_full = em.judge_correct(ans_full, expected, case.get("wrong_answers", []), case)
        result["configs"]["BM25+Full"] = {"answer": ans_full, "correct": ok_full,
                                           "keyword": kw_full, "retrieved": retrieved_full}
        time.sleep(0.05)

        for cfg in configs:
            ok = result["configs"][cfg]["correct"]
            retrieved = result["configs"][cfg]["retrieved"]
            totals[part]["correct"][cfg] += int(ok)
            totals["ALL"]["correct"][cfg] += int(ok)
            if part == "A":
                no_sup = all(rid not in sup_dc for rid in retrieved)
                if ok and no_sup:
                    totals["A"]["gt_no_sup"][cfg] += 1
            if part == "B":
                no_exp = all(rid not in exp_dc for rid in retrieved)
                if ok and no_exp:
                    totals["B"]["gt_no_exp"][cfg] += 1

        totals[part]["n"] += 1
        totals["ALL"]["n"] += 1
        per_case.append(result)

        if (ci + 1) % 20 == 0:
            print(f"[{ci+1}/{len(cases)}] part={part} "
                  f"BM25={totals['ALL']['correct']['BM25']} "
                  f"Mem0={totals['ALL']['correct']['Mem0']} "
                  f"Full={totals['ALL']['correct']['BM25+Full']}")
            snap = {"partial_at": ci + 1, "totals": totals}
            with open(RESULT_FILE, "w") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)
            em.save_judge_cache()

    # Summary
    def pct(c, n):
        return round(100.0 * c / n, 1) if n else 0.0

    summary = {"per_part": {}, "overall": {}, "CRR_partA": {}, "EAR_partB": {}}
    for p in "ABC":
        n = totals[p]["n"]
        summary["per_part"][p] = {"n": n}
        for c in configs:
            summary["per_part"][p][c] = {"correct": totals[p]["correct"][c],
                                          "pct": pct(totals[p]["correct"][c], n)}
    n_all = totals["ALL"]["n"]
    for c in configs:
        summary["overall"][c] = {"correct": totals["ALL"]["correct"][c],
                                  "pct": pct(totals["ALL"]["correct"][c], n_all)}
        summary["CRR_partA"][c] = {"correct": totals["A"]["gt_no_sup"][c],
                                    "pct": pct(totals["A"]["gt_no_sup"][c], totals["A"]["n"])}
        summary["EAR_partB"][c] = {"correct": totals["B"]["gt_no_exp"][c],
                                    "pct": pct(totals["B"]["gt_no_exp"][c], totals["B"]["n"])}

    # Merge with prior Contriever A / Full D for convenience
    reference = {}
    if PRIOR_EVAL.exists():
        prior = json.load(open(PRIOR_EVAL))
        ps = prior.get("summary", {})
        reference = {
            "ContrieverRAG (A)": {
                "per_part": {p: ps["per_part"][p]["A"] for p in "ABC"},
                "overall": ps["overall"]["A"],
                "CRR_partA": ps["CRR_partA"]["A"],
                "EAR_partB": ps["EAR_partB"]["A"],
                "n_partA": ps["per_part"]["A"]["n"],
                "n_partB": ps["per_part"]["B"]["n"],
            },
            "MemFSM Full (D)": {
                "per_part": {p: ps["per_part"][p]["D"] for p in "ABC"},
                "overall": ps["overall"]["D"],
                "CRR_partA": ps["CRR_partA"]["D"],
                "EAR_partB": ps["EAR_partB"]["D"],
                "n_partA": ps["per_part"]["A"]["n"],
                "n_partB": ps["per_part"]["B"]["n"],
            },
        }

    out = {"dataset_version": data.get("version", "v1"),
           "total_cases": len(cases),
           "summary": summary,
           "reference_configs": reference,
           "per_case": per_case}
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    em.save_judge_cache()

    print("\n===== BASELINES SUMMARY =====")
    print(f"{'System':<20} {'n':>4}  {'A%':>6} {'B%':>6} {'C%':>6} {'ALL%':>7}")
    rows = []
    if reference:
        for name, r in reference.items():
            rows.append((name, r["per_part"]["A"]["pct"], r["per_part"]["B"]["pct"],
                         r["per_part"]["C"]["pct"], r["overall"]["pct"]))
    for c in configs:
        rows.append((c, summary["per_part"]["A"][c]["pct"], summary["per_part"]["B"][c]["pct"],
                     summary["per_part"]["C"][c]["pct"], summary["overall"][c]["pct"]))
    for name, a, b, cc, allp in rows:
        print(f"{name:<20} {len(cases):>4}  {a:>5.1f}% {b:>5.1f}% {cc:>5.1f}% {allp:>6.1f}%")

    print("\nCRR (Part A):")
    if reference:
        for name, r in reference.items():
            v = r["CRR_partA"]
            print(f"  {name}: {v['pct']}% ({v['correct']}/{r['n_partA']})")
    for c in configs:
        v = summary["CRR_partA"][c]
        print(f"  {c}: {v['pct']}% ({v['correct']}/{totals['A']['n']})")

    print("\nEAR (Part B):")
    if reference:
        for name, r in reference.items():
            v = r["EAR_partB"]
            print(f"  {name}: {v['pct']}% ({v['correct']}/{r['n_partB']})")
    for c in configs:
        v = summary["EAR_partB"][c]
        print(f"  {c}: {v['pct']}% ({v['correct']}/{totals['B']['n']})")


if __name__ == "__main__":
    run()
