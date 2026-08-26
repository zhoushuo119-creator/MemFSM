#!/usr/bin/env python3
"""
eval_mab_memfsm_writetime.py — MemFSM write-time conflict detection on MAB CR.

Correct approach:
1. Parse all facts
2. For each fact (in order), detect conflicts against EARLIER facts using embedder cosine + LLM
3. Mark superseded facts
4. At query time, retrieve via BM25 from NON-superseded facts only
5. Generate answer

Uses: sentence-transformers/contriever-msmarco (downloaded from ModelScope)
"""

import json, os, re, sys, time, math
from pathlib import Path
from collections import defaultdict
import numpy as np
from rank_bm25 import BM25Okapi

SCRIPT_DIR = Path(__file__).parent
REPO_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

from openai import OpenAI
llm = OpenAI(api_key=API_KEY, base_url=API_BASE)

# Load embedder (contriever-msmarco, same as MemoryBank official)
print("Loading embedder (contriever-msmarco)...", flush=True)
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
from sentence_transformers import SentenceTransformer
import torch
embed_model = SentenceTransformer('facebook/contriever-msmarco')
print("  Embedder loaded.", flush=True)

CONFLICT_THRESHOLD = 0.70
TOP_K = 10
BATCH_SIZE = 64


def embed_texts(texts):
    """Embed texts using SentenceTransformer (MiniLM)."""
    embs = embed_model.encode(texts, show_progress_bar=False, batch_size=BATCH_SIZE)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / (norms + 1e-8)


def llm_call(messages, max_tokens=10, temperature=0.0):
    try:
        r = llm.chat.completions.create(
            model=MODEL, max_tokens=max_tokens, temperature=temperature,
            messages=messages)
        return r.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


def detect_superseded_writetime(facts):
    """
    Write-time conflict detection (the real MemFSM approach):
    For each fact i, check against all LATER facts j>i.
    If j contradicts i (same entity, different value), mark i as SUPERSEDED.

    Stage 1: cosine similarity > threshold
    Stage 2: LLM verification

    Returns: set of indices that are SUPERSEDED
    """
    if len(facts) <= 1:
        return set()

    print(f"      Embedding {len(facts)} facts...", flush=True)
    embs = embed_texts(facts)

    superseded = set()
    llm_checks = 0

    # For each fact, find its most similar LATER facts
    # (newer facts supersede older ones)
    print(f"      Detecting conflicts (θ={CONFLICT_THRESHOLD})...", flush=True)

    for i in range(len(facts)):
        if i in superseded:
            continue

        # Compute cosine with all later facts
        for j in range(i + 1, len(facts)):
            if j in superseded:
                continue

            cos_sim = float(np.dot(embs[i], embs[j]))

            if cos_sim >= CONFLICT_THRESHOLD:
                # Stage 2: LLM verification
                prompt = (
                    f"Do these two facts describe the SAME attribute of the SAME entity "
                    f"with DIFFERENT values (one updates/replaces the other)?\n\n"
                    f"Fact A (older): {facts[i]}\n"
                    f"Fact B (newer): {facts[j]}\n\n"
                    f"Reply ONLY 'yes' or 'no'."
                )
                answer = llm_call([{"role": "user", "content": prompt}], max_tokens=5)
                llm_checks += 1

                if answer.lower().startswith("yes"):
                    superseded.add(i)  # older fact is superseded
                    break  # no need to check more for fact i

                time.sleep(0.05)

        # Progress
        if (i + 1) % 100 == 0:
            print(f"        Processed {i+1}/{len(facts)}, superseded={len(superseded)}, llm_checks={llm_checks}", flush=True)

    print(f"      Done: {len(superseded)} superseded out of {len(facts)} ({len(superseded)/len(facts)*100:.1f}%), {llm_checks} LLM checks", flush=True)
    return superseded


def generate_answer(question, memories):
    if not memories:
        return "I don't know"
    ctx = "\n".join(f"- {m}" for m in memories[:10])
    return llm_call([
        {"role": "system", "content": "Answer based on the given facts. Be concise."},
        {"role": "user", "content": f"Facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"},
    ], max_tokens=50)


def subem(predicted, ground_truths):
    pred = predicted.lower().strip()
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return any(str(gt).lower().strip() in pred for gt in ground_truths)


def parse_mab_facts(context):
    facts = []
    for line in context.split("\n"):
        m = re.match(r'^(\d+)\.\s*(.*)', line.strip())
        if m and m.group(2).strip():
            facts.append(m.group(2).strip())
    return facts


def run(subset="6k", start_row=0, out_suffix=""):
    print(f"\n{'='*60}")
    print(f"  MemFSM (write-time conflict detection) on MAB CR ({subset})")
    print(f"{'='*60}\n")

    with open(DATA_DIR / "mab_cr_conflict_resolution.json") as f:
        all_rows = json.load(f)

    rows = [r for r in all_rows if subset in r["metadata"]["source"]]
    print(f"  {len(rows)} rows for {subset}")

    results_bare = defaultdict(lambda: {"correct": 0, "total": 0})
    results_memfsm = defaultdict(lambda: {"correct": 0, "total": 0})

    for row_idx, row in enumerate(rows):
        if row_idx < start_row:
            print(f"  [skipping row {row_idx} per --start-row]", flush=True)
            continue
        source = row["metadata"]["source"]
        facts = parse_mab_facts(row["context"])
        questions = row["questions"]
        answers = row["answers"]

        if not facts:
            continue

        print(f"\n  Row {row_idx} ({source}): {len(facts)} facts, {len(questions)} questions", flush=True)

        # ===== WRITE-TIME: detect conflicts =====
        superseded = detect_superseded_writetime(facts)
        active_facts = [f for i, f in enumerate(facts) if i not in superseded]
        print(f"    Active facts after MemFSM: {len(active_facts)}/{len(facts)}", flush=True)

        # ===== QUERY-TIME: answer questions =====
        correct_bare = 0
        correct_memfsm = 0

        for qi, (q, gt) in enumerate(zip(questions, answers)):
            if not q or not q.strip():
                continue

            # BARE: BM25 retrieve from ALL facts
            tokenized_all = [f.lower().split() for f in facts]
            bm25_all = BM25Okapi(tokenized_all)
            scores_all = bm25_all.get_scores(q.lower().split())
            top_all = np.argsort(scores_all)[::-1][:TOP_K]
            retrieved_bare = [facts[i] for i in top_all if scores_all[i] > 0]

            ans_bare = generate_answer(q, retrieved_bare)
            correct_bare += int(subem(ans_bare, gt))

            # MEMFSM: BM25 retrieve from ACTIVE facts only
            if active_facts:
                tokenized_active = [f.lower().split() for f in active_facts]
                bm25_active = BM25Okapi(tokenized_active)
                scores_active = bm25_active.get_scores(q.lower().split())
                top_active = np.argsort(scores_active)[::-1][:TOP_K]
                retrieved_memfsm = [active_facts[i] for i in top_active if scores_active[i] > 0]
            else:
                retrieved_memfsm = []

            ans_memfsm = generate_answer(q, retrieved_memfsm)
            correct_memfsm += int(subem(ans_memfsm, gt))

            time.sleep(0.1)

            if (qi + 1) % 20 == 0:
                print(f"    Q {qi+1}/{len(questions)}: bare={correct_bare} memfsm={correct_memfsm}", flush=True)

        results_bare[source]["correct"] += correct_bare
        results_bare[source]["total"] += len(questions)
        results_memfsm[source]["correct"] += correct_memfsm
        results_memfsm[source]["total"] += len(questions)

        print(f"    Final: bare={correct_bare}/{len(questions)} memfsm={correct_memfsm}/{len(questions)}", flush=True)

    # Summary
    tb = sum(r["correct"] for r in results_bare.values())
    tw = sum(r["correct"] for r in results_memfsm.values())
    tn = sum(r["total"] for r in results_bare.values())

    print(f"\n{'='*60}")
    print(f"  RESULTS: MAB CR ({subset})")
    print(f"{'='*60}")
    print(f"  BM25 bare (no MemFSM):  {tb}/{tn} = {tb/tn*100:.1f}%")
    print(f"  BM25 + MemFSM:          {tw}/{tn} = {tw/tn*100:.1f}%")
    print(f"  Delta:                   +{(tw-tb)/tn*100:.1f}pp")

    for source in sorted(results_bare.keys()):
        rb, rw = results_bare[source], results_memfsm[source]
        n = rb["total"]
        print(f"    {source}: bare={rb['correct']}/{n}={rb['correct']/n*100:.0f}% memfsm={rw['correct']}/{n}={rw['correct']/n*100:.0f}%")

    out = {
        "subset": subset, "theta": CONFLICT_THRESHOLD,
        "embedder": "sentence-transformers/contriever-msmarco",
        "retrieval": "BM25", "approach": "write-time conflict detection",
        "bare": {"correct": tb, "total": tn, "pct": tb/tn*100},
        "memfsm": {"correct": tw, "total": tn, "pct": tw/tn*100},
        "delta_pp": (tw - tb) / tn * 100,
        "per_source_bare": {k: dict(v) for k, v in results_bare.items()},
        "per_source_memfsm": {k: dict(v) for k, v in results_memfsm.items()},
    }
    out_path = RESULTS_DIR / "mab" / f"mab_memfsm_writetime_{subset}{out_suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Saved: {out_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="6k")
    parser.add_argument("--start-row", type=int, default=0,
                        help="skip the first N rows (their results must be merged manually)")
    parser.add_argument("--out-suffix", default="",
                        help="append suffix to output filename to avoid overwrite")
    args = parser.parse_args()
    run(args.subset, start_row=args.start_row, out_suffix=args.out_suffix)
