#!/usr/bin/env python3
"""Eff-3: MAB scale cost study — measure per-query D retrieval + conflict-
candidate detection timing at 6K/32K/64K MAB CR corpora (without LLM calls;
LLM cost is already captured in Eff-1/2). Shows scaling behavior of the
deterministic pipeline components.

Output: profile_mab_scale.json

Pragmatic: uses first 10 facts from each corpus as memory pool proxies; samples
20 queries per scale; measures embed + similarity + entity grouping + candidate
count + retrieval wall-time.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, time, re, os
from pathlib import Path
from collections import defaultdict
import numpy as np
import sys

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))

# Use the same encoder as MAB eval (all-MiniLM)
print("Loading embedder...", flush=True)
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
def embed(texts):
    return np.asarray(encoder.encode(list(texts), show_progress_bar=False), dtype=np.float32)
print("  OK", flush=True)

OUT = Path(f"{_REPO}/results/efficiency/profile_mab_scale.json")
SCALES = ["6k", "32k", "64k"]
N_SAMPLE_QUERIES = 20
COSINE_THRESHOLD = 0.70

DATA_BASE = Path(f"{_REPO}/data/memory-agent-bench-main/test_cases")


def parse_facts(context):
    return [l.strip() for l in (context or "").split("\n") if l.strip()]


def extract_entity_regex(text):
    """Simple entity extractor - matches typical MAB format 'subject's property'."""
    m = re.match(r"^(?:[Uu]ser|[Tt]he user)'?s?\s+([A-Za-z ]+?)(?:\s+(?:is|are|has|was))", text)
    if m:
        return m.group(1).lower().strip()
    m = re.match(r"^([A-Za-z ]+?)\s+(?:is|are|has|was)", text)
    if m:
        return m.group(1).lower().strip()
    return text[:30].lower()


def scale_profile(rows):
    """For one MAB subset (20 queries), measure D-pipeline cost."""
    per_q = []
    for row_idx, row in enumerate(rows[:N_SAMPLE_QUERIES]):
        context = row.get("context", "")
        facts = parse_facts(context)
        if not facts:
            continue
        questions = row.get("questions", [])
        if not questions:
            continue
        query = questions[0]

        # Step 1: embed memories
        t0 = time.time()
        embs = embed(facts)
        embed_wall = time.time() - t0

        # Step 2: embed query + similarity
        t0 = time.time()
        q_emb = embed([query])[0]
        scores = np.dot(embs, q_emb)
        retrieval_wall = time.time() - t0

        # Step 3: entity grouping for conflict candidates
        t0 = time.time()
        entities = [extract_entity_regex(f) for f in facts]
        groups = defaultdict(list)
        for i, e in enumerate(entities):
            groups[e].append(i)
        n_candidates = 0
        for e, idxs in groups.items():
            if len(idxs) < 2:
                continue
            subE = embs[idxs]
            sim = np.dot(subE, subE.T)
            for a in range(len(idxs)):
                for b in range(a + 1, len(idxs)):
                    if sim[a][b] > COSINE_THRESHOLD and facts[idxs[a]] != facts[idxs[b]]:
                        n_candidates += 1
        conflict_cand_wall = time.time() - t0

        per_q.append({
            "n_facts": len(facts),
            "embed_wall_s": embed_wall,
            "retrieval_wall_s": retrieval_wall,
            "conflict_candidate_wall_s": conflict_cand_wall,
            "n_conflict_candidates": n_candidates,
            "total_deterministic_wall_s": embed_wall + retrieval_wall + conflict_cand_wall,
        })
    return per_q


def load_mab_subset(scale):
    """Load MAB CR rows at a given scale (filters HF dataset by scale string)."""
    from datasets import load_dataset
    ds = load_dataset("ai-hyz/MemoryAgentBench", split="Conflict_Resolution")
    rows = []
    for r in ds:
        src = r.get("metadata", {}).get("source", "")
        if scale in src:
            rows.append({"context": r.get("context", ""),
                         "questions": r.get("questions", []),
                         "source": src})
    return rows


def main():
    print("Eff-3: MAB scale cost study", flush=True)
    results = {}
    for scale in SCALES:
        print(f"\n[{scale}] loading...", flush=True)
        rows = load_mab_subset(scale)
        if not rows:
            print(f"  no data found for scale={scale}", flush=True)
            continue
        # Find first row with concrete fact list
        use_rows = [r for r in rows if r.get("context", "").strip()][:N_SAMPLE_QUERIES]
        if not use_rows:
            print(f"  no rows with context found", flush=True)
            continue
        print(f"  profiling {len(use_rows)} queries on {scale} corpus", flush=True)
        per_q = scale_profile(use_rows)
        if not per_q:
            continue
        n_facts = per_q[0]["n_facts"]
        means = {k: float(np.mean([q[k] for q in per_q]))
                 for k in ["embed_wall_s", "retrieval_wall_s", "conflict_candidate_wall_s",
                           "n_conflict_candidates", "total_deterministic_wall_s"]}
        results[scale] = {
            "n_queries": len(per_q),
            "n_facts_per_row": n_facts,
            "means": means,
            "per_query": per_q,
        }
        print(f"  n_facts={n_facts}  embed={means['embed_wall_s']:.2f}s  "
              f"retr={means['retrieval_wall_s']:.4f}s  "
              f"conflict_cand={means['conflict_candidate_wall_s']:.3f}s  "
              f"#cands={means['n_conflict_candidates']:.1f}", flush=True)

    out = {"model": "deterministic-only (no LLM)",
           "cosine_threshold": COSINE_THRESHOLD,
           "results": results}
    json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

    print(f"\n{'=' * 88}\n  Eff-3: MAB scale cost (deterministic pipeline only)\n{'=' * 88}")
    print(f"  {'Scale':<6} {'n_q':>4} {'#facts':>7} {'embed':>8} {'retr':>8} {'confl_cand':>11} {'#cands':>8} {'total':>7}")
    for scale in SCALES:
        if scale not in results:
            continue
        r = results[scale]
        m = r["means"]
        print(f"  {scale:<6} {r['n_queries']:>4} {r['n_facts_per_row']:>7} "
              f"{m['embed_wall_s']:>7.2f}s {m['retrieval_wall_s']:>7.4f}s "
              f"{m['conflict_candidate_wall_s']:>10.3f}s "
              f"{m['n_conflict_candidates']:>7.1f} "
              f"{m['total_deterministic_wall_s']:>6.2f}s")

    print(f"\nSaved: {OUT}")


if __name__ == "__main__":
    main()
