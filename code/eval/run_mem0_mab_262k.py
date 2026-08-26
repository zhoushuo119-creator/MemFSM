#!/usr/bin/env python3
"""
run_mem0_mab_262k.py — Mem0 × MemoryAgentBench Conflict-Resolution (262K subset).

Adapted from run_mem0_lme_ku_opus.py. For each MAB CR-262K row (sh + mh), we
spin up a per-row Mem0 user_id, add all parsed facts from that row's haystack
context, then for each question search Mem0 and answer with Claude Opus
(via an OpenAI-compatible endpoint). We score with F1, EM and SubEM.

Notes
-----
- The 262K context per row is too large to dump into a single user_id and still
  expect Mem0 to return useful hits. Following the per-question pattern from
  run_mem0_lme_ku_opus.py we cap per-row facts to MAX_FACTS_PER_USER (newest
  kept) — this is the same heuristic Mem0 paper authors use for very long
  haystacks.
- Output: results/mab/mem0_mab_262k.json.
"""

import json
import os
import re
import sys
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import requests

SCRIPT_DIR = Path(__file__).parent
REPO_DIR = SCRIPT_DIR.parent.parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"

# ─── API config (same gateway, same models, same keys as the LME script) ────
API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")  # 4o-mini-class for Mem0 internal LLM

# Claude Opus answering endpoint (same as LME version)
OPUS_API_KEY = os.environ.get("OPUS_API_KEY", "")
OPUS_BASE_URL = os.environ.get("OPUS_BASE_URL", "https://api.anthropic.com/v1/messages")
OPUS_MODEL = os.environ.get("OPUS_MODEL", "claude-opus-4-7")

# Mem0 + embedder + vector store
MEM0_CONFIG = {
    "llm": {
        "provider": "openai",
        "config": {
            "model": MODEL,
            "api_key": API_KEY,
            "openai_base_url": API_BASE,
        },
    },
    "embedder": {
        "provider": "huggingface",
        "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"},
    },
    "vector_store": {
        "provider": "chroma",
        "config": {
            "collection_name": "mem0_mab_262k",
            "path": "/tmp/mem0_mab_262k_chroma",
        },
    },
}

# Cap facts per row. Mem0 quality + latency degrade above ~300; LME script uses 300 too.
MAX_FACTS_PER_USER = int(os.environ.get("MEM0_MAB_MAX_FACTS", "1000"))
SEARCH_TOPK = 10
ADD_SLEEP = 0.02
QUERY_SLEEP = 0.1
ADD_RETRIES = 2

DATA_FILE = DATA_DIR / "mab_cr_conflict_resolution.json"
SUBSET = "262k"  # rows whose source contains "262k"

# ─── Helpers ────────────────────────────────────────────────────────────────


def parse_mab_facts(context: str):
    """MAB rows store facts as a numbered list in the 'context' field. Lines
    look like '1. Alice's favorite color is red.' Strip the leading number."""
    facts = []
    for line in context.split("\n"):
        m = re.match(r"^\s*(\d+)\.\s*(.*)", line)
        if m and m.group(2).strip():
            facts.append(m.group(2).strip())
    return facts


def call_opus(question: str, context: str, max_retries: int = 3, timeout: int = 60) -> str:
    """Call the Claude Opus endpoint with simple retry."""
    user = (
        "Based on the retrieved memory facts, answer the question concisely.\n\n"
        f"Memory facts:\n{context}\n\nQuestion: {question}\nAnswer:"
    )
    payload = {
        "model": OPUS_MODEL,
        "max_tokens": 200,
        "messages": [{"role": "user", "content": user}],
        "temperature": 0.0,
    }
    headers = {
        # Bearer for OpenAI-compatible proxies; x-api-key for the public Anthropic API.
        "Authorization": f"Bearer {OPUS_API_KEY}",
        "x-api-key": OPUS_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    last_err = ""
    for attempt in range(max_retries):
        try:
            r = requests.post(OPUS_BASE_URL, headers=headers, json=payload, timeout=timeout)
            if r.status_code == 200:
                for block in r.json().get("content", []):
                    if block.get("type") == "text":
                        return block["text"].strip()
                return ""
            last_err = f"http {r.status_code}: {r.text[:120]}"
        except Exception as e:
            last_err = repr(e)
        time.sleep(1.5 * (attempt + 1))
    print(f"    Opus call failed after {max_retries}: {last_err}", flush=True)
    return ""


def normalize(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9一-鿿\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_f1(prediction, reference) -> float:
    pred = normalize(prediction).split()
    ref = normalize(reference).split()
    if not pred or not ref:
        return 0.0
    common = {}
    for t in pred:
        common[t] = common.get(t, 0) + 1
    overlap = 0
    seen = {}
    for t in ref:
        if common.get(t, 0) > seen.get(t, 0):
            seen[t] = seen.get(t, 0) + 1
            overlap += 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred)
    recall = overlap / len(ref)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction, reference) -> int:
    return int(normalize(prediction) == normalize(reference))


def sub_em(prediction, references) -> int:
    pred = normalize(prediction)
    if isinstance(references, str):
        references = [references]
    for r in references:
        rr = normalize(r)
        if rr and rr in pred:
            return 1
    return 0


def best_over_refs(fn, prediction, references):
    if isinstance(references, str):
        references = [references]
    if not references:
        return 0.0
    return max(fn(prediction, r) for r in references)


# ─── Main ───────────────────────────────────────────────────────────────────


def run():
    print(f"\n{'='*64}\n  Mem0 × MAB CR (262K) — Claude Opus\n{'='*64}\n", flush=True)

    with open(DATA_FILE) as f:
        all_rows = json.load(f)
    rows = [r for r in all_rows if SUBSET in r.get("metadata", {}).get("source", "")]
    print(f"  {len(rows)} rows in 262K subset", flush=True)

    # Lazy import so that import errors print clearly
    from mem0 import Memory  # noqa: E402

    mem = Memory.from_config(MEM0_CONFIG)

    per_question = []
    per_source = defaultdict(lambda: {"f1": [], "em": [], "subem": []})
    n_total_questions = sum(len([q for q in r.get("questions", []) if q and q.strip()]) for r in rows)
    print(f"  total questions: {n_total_questions}", flush=True)

    qi_global = 0
    for row_idx, row in enumerate(rows):
        source = row["metadata"]["source"]
        context = row.get("context", "")
        questions = row.get("questions", [])
        answers = row.get("answers", [])

        facts = parse_mab_facts(context)
        if not facts:
            print(f"  [row {row_idx}] {source}: no facts parsed, skipping", flush=True)
            continue

        # Cap to most recent MAX_FACTS_PER_USER (later facts supersede earlier ones)
        if len(facts) > MAX_FACTS_PER_USER:
            facts = facts[-MAX_FACTS_PER_USER:]

        user_id = f"mab_262k_row{row_idx}"
        try:
            mem.delete_all(user_id=user_id)
        except Exception:
            pass

        print(f"\n  [row {row_idx}] {source}: {len(facts)} facts, {len(questions)} questions", flush=True)
        t0 = time.time()
        for fi, fact in enumerate(facts):
            for attempt in range(ADD_RETRIES):
                try:
                    mem.add(
                        [
                            {"role": "user", "content": fact},
                            {"role": "assistant", "content": "OK"},
                        ],
                        user_id=user_id,
                    )
                    break
                except Exception as e:
                    if attempt == ADD_RETRIES - 1 and fi < 5:
                        print(f"    add err [{fi}]: {e}", flush=True)
                    time.sleep(0.5)
            time.sleep(ADD_SLEEP)
            if (fi + 1) % 200 == 0:
                rate = (fi + 1) / max(time.time() - t0, 1e-6)
                eta_min = (len(facts) - (fi + 1)) / max(rate, 1e-6) / 60
                print(f"    added {fi+1}/{len(facts)}  rate={rate:.1f}/s  ETA={eta_min:.1f}min", flush=True)
        print(f"    populate done in {(time.time() - t0)/60:.1f} min", flush=True)

        for qi, (question, gold) in enumerate(zip(questions, answers)):
            if not question or not str(question).strip():
                continue
            qi_global += 1

            # Search Mem0
            try:
                try:
                    sr = mem.search(query=question, filters={"user_id": user_id}, limit=SEARCH_TOPK)
                except (TypeError, ValueError):
                    sr = mem.search(question, user_id=user_id, limit=SEARCH_TOPK)
                if isinstance(sr, dict) and "results" in sr:
                    retrieved = [r.get("memory", r.get("text", "")) for r in sr["results"][:SEARCH_TOPK]]
                elif isinstance(sr, list):
                    retrieved = [r.get("memory", r.get("text", str(r))) for r in sr[:SEARCH_TOPK]]
                else:
                    retrieved = []
            except Exception as e:
                print(f"    search err: {e}", flush=True)
                retrieved = []

            ctx = "\n".join(f"- {r}" for r in retrieved if r)
            ans = call_opus(question, ctx)

            f1 = best_over_refs(token_f1, ans, gold)
            em = best_over_refs(exact_match, ans, gold)
            subem = sub_em(ans, gold)

            per_question.append({
                "qi": qi_global,
                "row_idx": row_idx,
                "source": source,
                "question": question,
                "gold": gold,
                "answer": ans,
                "n_retrieved": len(retrieved),
                "f1": f1,
                "em": em,
                "subem": subem,
            })
            per_source[source]["f1"].append(f1)
            per_source[source]["em"].append(em)
            per_source[source]["subem"].append(subem)

            running_f1 = float(np.mean([p["f1"] for p in per_question])) * 100
            running_subem = float(np.mean([p["subem"] for p in per_question])) * 100
            print(
                f"  Q{qi_global}/{n_total_questions}: f1={f1:.3f} em={em} subem={subem}"
                f"  (running f1={running_f1:.1f}% subem={running_subem:.1f}%)",
                flush=True,
            )
            time.sleep(QUERY_SLEEP)

        # Cleanup user_id between rows
        try:
            mem.delete_all(user_id=user_id)
        except Exception:
            pass

    # Aggregate
    if not per_question:
        print("\n  No questions evaluated; nothing to save.", flush=True)
        return

    f1_all = [p["f1"] for p in per_question]
    em_all = [p["em"] for p in per_question]
    subem_all = [p["subem"] for p in per_question]

    summary = {
        "system": "Mem0",
        "backbone": "Claude Opus (claude-opus-4-7)",
        "internal_llm": MODEL,
        "dataset": "MAB-CR-262K",
        "subset": SUBSET,
        "n": len(per_question),
        "max_facts_per_user": MAX_FACTS_PER_USER,
        "mean_f1": float(np.mean(f1_all)) * 100,
        "mean_em": float(np.mean(em_all)) * 100,
        "mean_subem": float(np.mean(subem_all)) * 100,
        "per_source": {
            src: {
                "n": len(v["f1"]),
                "f1": float(np.mean(v["f1"])) * 100,
                "em": float(np.mean(v["em"])) * 100,
                "subem": float(np.mean(v["subem"])) * 100,
            }
            for src, v in per_source.items()
        },
        "per_question": per_question,
    }

    print(f"\n{'='*64}")
    print(f"  Mem0 × MAB-CR-262K (Opus): n={summary['n']}")
    print(f"    F1   = {summary['mean_f1']:.2f}%")
    print(f"    EM   = {summary['mean_em']:.2f}%")
    print(f"    SubEM= {summary['mean_subem']:.2f}%")
    for src, v in summary["per_source"].items():
        print(f"    {src:>32}: n={v['n']:>3}  f1={v['f1']:.1f}%  subem={v['subem']:.1f}%")
    print(f"{'='*64}\n")

    out_path = RESULTS_DIR / "mab" / "mem0_mab_262k.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    run()
