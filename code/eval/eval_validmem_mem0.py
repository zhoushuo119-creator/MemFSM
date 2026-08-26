#!/usr/bin/env python3
"""
Real Mem0 on ValidMem v1.

Configs:
  - Mem0 (native): m.add() with default infer=True (LLM add/update/delete),
    then m.search(limit=10). Its native conflict handling is the only filter.
  - Mem0 + MemFSM: m.search(limit=20), then MemFSM two-stage conflict +
    type-aware scoring + expired filter, keep top-10.

Mem0 config: HuggingFace all-MiniLM-L6-v2 embedder + Chroma persistent store.
Internal GPT-4o-mini for Mem0's LLM ops and for answer + judge.
Reuses judge cache from eval_validmem.py.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import os
import json
import re
import sys
import time
import random
import shutil
import numpy as np
from pathlib import Path
from collections import defaultdict

from sentence_transformers import SentenceTransformer
from openai import OpenAI

sys.path.insert(0, f"{_REPO}/code/eval")
import eval_validmem as em

from mem0 import Memory

EVAL_API_KEY = os.environ.get("LLM_API_KEY", "")
EVAL_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
EVAL_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem_preqc.json")
RESULTS_DIR = Path(f"{_REPO}/results")
RESULT_FILE = RESULTS_DIR / "validmem_mem0.json"
CHROMA_PATH = Path(f"{_REPO}/data/chroma_validmem")

TOP_K = 10
IRRELEVANT_NOISE_K = 5
ALIGN_SIM_THRESHOLD = 0.85

random.seed(42)
encoder_msmarco = SentenceTransformer("facebook/contriever-msmarco")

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
        "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
    },
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "validmem_eval",
            "path": str(CHROMA_PATH),
        },
    },
}


def encode_contriever(texts):
    embs = encoder_msmarco.encode(texts, batch_size=128, show_progress_bar=False,
                                    normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)


def mem0_add(client, user_id, text, max_retries=3):
    for attempt in range(max_retries):
        try:
            return client.add(text, user_id=user_id)
        except Exception as e:
            print(f"  mem0 add error: {e}, retry {attempt+1}")
            time.sleep(2)
    return {"results": []}


def mem0_search(client, user_id, query, limit, max_retries=3):
    for attempt in range(max_retries):
        try:
            try:
                return client.search(query=query, filters={"user_id": user_id}, limit=limit)
            except (TypeError, ValueError):
                return client.search(query, user_id=user_id, limit=limit)
        except Exception as e:
            print(f"  mem0 search error: {e}, retry {attempt+1}")
            time.sleep(2)
    return {"results": []}


def mem0_delete_all(client, user_id):
    try:
        client.delete_all(user_id=user_id)
    except Exception:
        pass


def parse_hits(res):
    """Return list of (text, memory_id_from_mem0) tuples in order."""
    hits = res.get("results", res) if isinstance(res, dict) else res
    out = []
    for h in hits or []:
        if isinstance(h, dict):
            text = h.get("memory") or h.get("text") or h.get("content")
            mid = h.get("id")
            if text:
                out.append((text, mid))
    return out


def align_to_pool(hits_texts, pool_descs, pool_ids):
    """Align Mem0 returned texts to our pool. Returns (aligned_indices, all_texts_in_order).
    Always keeps every Mem0 hit's text in output (Mem0 may rewrite/consolidate).
    aligned_indices lists only those that map into pool (for filtering) in matching order.
    """
    desc_to_idx = {d.strip(): i for i, d in enumerate(pool_descs)}
    text_only = [t for t, _ in hits_texts]
    texts = []
    aligned = {}  # text-index -> pool_idx
    if hits_texts:
        hits_embs = encode_contriever(text_only)
        pool_embs = encode_contriever(pool_descs) if pool_descs else None
    seen_pool = set()
    for i, (t, _) in enumerate(hits_texts):
        texts.append(t)
        if t.strip() in desc_to_idx:
            j = desc_to_idx[t.strip()]
            if j not in seen_pool:
                aligned[i] = j
                seen_pool.add(j)
            continue
        if pool_embs is not None and len(pool_embs) > 0:
            sims = np.dot(pool_embs, hits_embs[i])
            j = int(np.argmax(sims))
            if sims[j] > ALIGN_SIM_THRESHOLD and j not in seen_pool:
                aligned[i] = j
                seen_pool.add(j)
    return aligned, texts


def filter_with_memfsm(aligned, texts, mems, pool_embs, current_day, top_k=TOP_K):
    """Apply MemFSM filters to Mem0 hits while preserving rewritten texts.
    aligned: {hit_index -> pool_index} map.
    Returns (kept_texts, kept_pool_idxs).
    """
    # Compute superseded over the aligned pool subset only (avoid filtering across unrelated mems)
    aligned_pool_idxs = list(set(aligned.values()))
    superseded_pool_global = set()
    if len(aligned_pool_idxs) >= 2:
        sub_mems = [mems[i] for i in aligned_pool_idxs]
        sub_embs = pool_embs[aligned_pool_idxs]
        sup_local = em.detect_conflicts(sub_mems, sub_embs, em.SHARED_CACHE)
        superseded_pool_global = {aligned_pool_idxs[i] for i in sup_local}

    kept_texts = []
    kept_pool = []
    for i, t in enumerate(texts):
        if i in aligned:
            pi = aligned[i]
            if pi in superseded_pool_global:
                continue
            if em.is_expired(mems[pi], current_day):
                continue
            kept_texts.append(t)
            kept_pool.append(pi)
        else:
            # Unaligned (Mem0 rewrote/consolidated) — trust Mem0's output
            kept_texts.append(t)
        if len(kept_texts) >= top_k:
            break
    return kept_texts, kept_pool


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    # Clean chroma store
    if CHROMA_PATH.exists():
        shutil.rmtree(CHROMA_PATH)
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    all_mem_ids = list(memories_by_id.keys())
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} cases")

    print("Initializing Mem0 (all-MiniLM-L6-v2 + chroma persistent)...")
    mem0_client = Memory.from_config(MEM0_CONFIG)
    print("Mem0 ready")

    configs = ["Mem0-native", "Mem0+MemFSM"]
    totals = {
        "A": {"n": 0, "correct": {c: 0 for c in configs}, "gt_no_sup": {c: 0 for c in configs}},
        "B": {"n": 0, "correct": {c: 0 for c in configs}, "gt_no_exp": {c: 0 for c in configs}},
        "C": {"n": 0, "correct": {c: 0 for c in configs}},
        "ALL": {"n": 0, "correct": {c: 0 for c in configs}},
    }
    per_case = []

    t0 = time.time()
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
        pool_embs = encode_contriever(descs)

        # Populate Mem0 (fresh per case via user_id)
        user_id = f"case_{case['id']}"
        mem0_delete_all(mem0_client, user_id)
        # order: add in chronological order so Mem0's update/delete logic sees older-then-newer
        order_by_day = sorted(range(len(mems)), key=lambda i: int(mems[i].get("created_day", 0)))
        for i in order_by_day:
            mem0_add(mem0_client, user_id, descs[i])

        result = {"id": case["id"], "part": part, "subcategory": case.get("subcategory", ""),
                  "configs": {}}

        # --- Mem0 native ---
        res_native = mem0_search(mem0_client, user_id, query, limit=TOP_K)
        hits_native = parse_hits(res_native)
        aligned_n, texts_native = align_to_pool(hits_native, descs, mem_ids)
        retrieved_native = [mem_ids[j] for j in aligned_n.values()]
        ans_native = em.generate_answer(texts_native, query)
        ok_n, kw_n = em.judge_correct(ans_native, expected, case.get("wrong_answers", []), case)
        result["configs"]["Mem0-native"] = {"answer": ans_native, "correct": ok_n,
                                             "keyword": kw_n, "retrieved": retrieved_native,
                                             "n_hits": len(hits_native),
                                             "n_aligned": len(aligned_n)}

        # --- Mem0 + MemFSM ---
        res_wide = mem0_search(mem0_client, user_id, query, limit=TOP_K * 2)
        hits_wide = parse_hits(res_wide)
        aligned_w, texts_wide = align_to_pool(hits_wide, descs, mem_ids)
        kept_texts, kept_pool = filter_with_memfsm(aligned_w, texts_wide, mems, pool_embs, cd, TOP_K)
        retrieved_mos = [mem_ids[j] for j in kept_pool]
        ans_mos = em.generate_answer(kept_texts, query)
        ok_m, kw_m = em.judge_correct(ans_mos, expected, case.get("wrong_answers", []), case)
        result["configs"]["Mem0+MemFSM"] = {"answer": ans_mos, "correct": ok_m,
                                                "keyword": kw_m, "retrieved": retrieved_mos,
                                                "n_wide_hits": len(hits_wide),
                                                "n_aligned": len(aligned_w),
                                                "n_kept": len(kept_texts)}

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
            elapsed = time.time() - t0
            rate = (ci + 1) / elapsed
            eta_s = (len(cases) - (ci + 1)) / max(rate, 1e-6)
            print(f"[{ci+1}/{len(cases)}] part={part} "
                  f"native={totals['ALL']['correct']['Mem0-native']} "
                  f"+MOS={totals['ALL']['correct']['Mem0+MemFSM']} "
                  f"rate={rate:.2f}cps ETA={eta_s/60:.0f}min")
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

    out = {"dataset_version": data.get("version", "v1"),
           "total_cases": len(cases),
           "mem0_config": {"embedder": "sentence-transformers/all-MiniLM-L6-v2",
                           "vector_store": "chroma persistent",
                           "llm": EVAL_MODEL,
                           "add_infer": True},
           "summary": summary,
           "per_case": per_case}
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    em.save_judge_cache()

    print("\n===== Mem0 (native vs +MemFSM) =====")
    print(f"{'System':<18} {'n':>4}  {'A%':>6} {'B%':>6} {'C%':>6} {'ALL%':>7}")
    for c in configs:
        a = summary["per_part"]["A"][c]["pct"]
        b = summary["per_part"]["B"][c]["pct"]
        cc = summary["per_part"]["C"][c]["pct"]
        ov = summary["overall"][c]["pct"]
        print(f"{c:<18} {len(cases):>4}  {a:>5.1f}% {b:>5.1f}% {cc:>5.1f}% {ov:>6.1f}%")
    print("\nCRR (Part A):")
    for c in configs:
        v = summary["CRR_partA"][c]
        print(f"  {c}: {v['pct']}% ({v['correct']}/{totals['A']['n']})")
    print("\nEAR (Part B):")
    for c in configs:
        v = summary["EAR_partB"][c]
        print(f"  {c}: {v['pct']}% ({v['correct']}/{totals['B']['n']})")


if __name__ == "__main__":
    run()
