#!/usr/bin/env python3
"""
LangChain RAG (FAISS + custom ContrieverEmbeddings) on ValidMem v1.

Two configs:
  - LangChain RAG (baseline): similarity_search(query, k=10), no filter.
  - LangChain + MemFSM:    similarity_search(query, k=30), then MemFSM filters
                             (two-stage conflict + type-aware + expired), keep top-10.

Reuses judge cache from eval_validmem.py for consistency.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import re
import sys
import time
import random
import numpy as np
from pathlib import Path
from typing import List

sys.path.insert(0, f"{_REPO}/code/eval")
import eval_validmem as em

from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem_preqc.json")
RESULTS_DIR = Path(f"{_REPO}/results")
RESULT_FILE = RESULTS_DIR / "validmem_langchain.json"
PRIOR_V2 = RESULTS_DIR / "validmem_eval_v2.json"
PRIOR_BL = RESULTS_DIR / "validmem_baselines.json"
PRIOR_MEM0 = RESULTS_DIR / "validmem_mem0.json"

TOP_K = 10
RETRIEVE_EXTRA = 20
IRRELEVANT_NOISE_K = 15

random.seed(42)
encoder = SentenceTransformer("facebook/contriever-msmarco")


class ContrieverEmbeddings(Embeddings):
    def __init__(self, model):
        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        embs = self.model.encode(texts, batch_size=128, show_progress_bar=False,
                                  normalize_embeddings=True)
        return np.array(embs, dtype=np.float32).tolist()

    def embed_query(self, text: str) -> List[float]:
        emb = self.model.encode([text], show_progress_bar=False,
                                 normalize_embeddings=True)[0]
        return np.array(emb, dtype=np.float32).tolist()


embeddings = ContrieverEmbeddings(encoder)


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    all_mem_ids = list(memories_by_id.keys())
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} cases")

    configs = ["LangChain-RAG", "LangChain+MemFSM"]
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
        # Pre-embed once for MemFSM filter reuse
        pool_embs = em.encode(descs)

        # Build LangChain FAISS vectorstore using pre-computed embeddings (avoid redundant encoding)
        text_embeddings = list(zip(descs, pool_embs.tolist()))
        metadatas = [{"idx": i, "mem_id": mem_ids[i]} for i in range(len(mems))]
        vs = FAISS.from_embeddings(text_embeddings=text_embeddings,
                                     embedding=embeddings, metadatas=metadatas)

        result = {"id": case["id"], "part": part, "subcategory": case.get("subcategory", ""),
                  "configs": {}}

        # LangChain RAG baseline: top-10 similarity_search
        docs_a = vs.similarity_search(query, k=TOP_K)
        idxs_a = [int(d.metadata["idx"]) for d in docs_a]
        retrieved_a = [mem_ids[i] for i in idxs_a]
        ans_a = em.generate_answer([descs[i] for i in idxs_a], query)
        ok_a, kw_a = em.judge_correct(ans_a, expected, case.get("wrong_answers", []), case)
        result["configs"]["LangChain-RAG"] = {"answer": ans_a, "correct": ok_a,
                                                "keyword": kw_a, "retrieved": retrieved_a}

        # LangChain + MemFSM: wide retrieve, then apply MemFSM filters
        docs_w = vs.similarity_search(query, k=TOP_K + RETRIEVE_EXTRA)
        wide_idxs = [int(d.metadata["idx"]) for d in docs_w]
        # Conflict detection on the pool (shared across configs)
        superseded_local = em.detect_conflicts(mems, pool_embs, em.SHARED_CACHE)
        # Apply filters and keep order, top-10
        excluded = set(int(i) for i in superseded_local)
        for i, m in enumerate(mems):
            if em.is_expired(m, cd):
                excluded.add(i)
        # Type-aware rerank within wide candidates
        q_emb = em.encode([query])[0]
        def score(i):
            sim = float(np.dot(pool_embs[i], q_emb))
            return em.type_aware_score(sim, mems[i], cd)
        # wide_idxs is in LangChain's cosine order already; we re-score with type-aware to pick top-10
        filtered = [i for i in wide_idxs if i not in excluded]
        filtered.sort(key=score, reverse=True)
        idxs_m = filtered[:TOP_K]
        retrieved_m = [mem_ids[i] for i in idxs_m]
        ans_m = em.generate_answer([descs[i] for i in idxs_m], query)
        ok_m, kw_m = em.judge_correct(ans_m, expected, case.get("wrong_answers", []), case)
        result["configs"]["LangChain+MemFSM"] = {"answer": ans_m, "correct": ok_m,
                                                     "keyword": kw_m, "retrieved": retrieved_m}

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
                  f"RAG={totals['ALL']['correct']['LangChain-RAG']} "
                  f"+MOS={totals['ALL']['correct']['LangChain+MemFSM']} "
                  f"ETA={eta_s/60:.0f}min")
            em.save_judge_cache()
            with open(RESULT_FILE, "w") as f:
                json.dump({"partial_at": ci + 1, "totals": totals}, f, ensure_ascii=False, indent=2)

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
           "dataset_state": "fixed_current_day",  # aligned with v2
           "total_cases": len(cases),
           "summary": summary,
           "per_case": per_case}
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    em.save_judge_cache()

    print("\n===== LangChain RAG vs LangChain+MemFSM =====")
    print(f"{'System':<20} {'A%':>6} {'B%':>6} {'C%':>6} {'ALL%':>7}")
    for c in configs:
        a = summary["per_part"]["A"][c]["pct"]
        b = summary["per_part"]["B"][c]["pct"]
        cc = summary["per_part"]["C"][c]["pct"]
        ov = summary["overall"][c]["pct"]
        print(f"{c:<20} {a:>5.1f}% {b:>5.1f}% {cc:>5.1f}% {ov:>6.1f}%")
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
