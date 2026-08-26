#!/usr/bin/env python3
"""
eval_mab_real_mem0.py — 真 Mem0 在 MAB CR 上的表现
用 mem0ai 库的真实 add/search 流程。
"""

import json
import os
import re
import sys
import time
import argparse
from pathlib import Path
from collections import defaultdict

SCRIPT_DIR = Path(__file__).parent

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
from openai import OpenAI
answer_llm = OpenAI(api_key=API_KEY, base_url=API_BASE)


def parse_facts(context):
    facts = []
    for line in context.split("\n"):
        m = re.match(r'^(\d+)\.\s*(.*)', line.strip())
        if m and m.group(2).strip():
            facts.append(m.group(2).strip())
    return facts


def generate_answer(question, memories):
    if not memories:
        return "I don't know"
    ctx = "\n".join(f"- {m}" for m in memories[:10])
    try:
        resp = answer_llm.chat.completions.create(
            model=MODEL, max_tokens=50, temperature=0.0,
            messages=[
                {"role": "system", "content": "Answer based on the given facts. Prefer newer info if conflicts exist."},
                {"role": "user", "content": f"Facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"},
            ])
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"


def subem(predicted, ground_truths):
    pred = predicted.lower().strip()
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    return any(str(gt).lower().strip() in pred for gt in ground_truths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="6k", help="6k, 32k, 64k, 262k, or all")
    args = parser.parse_args()

    print("Loading MemoryAgentBench CR...", flush=True)
    from datasets import load_dataset
    dataset = load_dataset("ai-hyz/MemoryAgentBench", split="Conflict_Resolution")

    if args.subset == "all":
        rows = list(dataset)
    else:
        rows = [r for r in dataset if args.subset in r["metadata"]["source"]]
    print(f"  {len(rows)} rows ({args.subset})", flush=True)

    try:
        from mem0 import Memory
        print("  mem0ai imported OK", flush=True)
    except ImportError:
        print("  ERROR: pip install mem0ai first!")
        return

    # Use a Mem0 config compatible with our internal API and HuggingFace embedder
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
                "collection_name": f"mab_real_mem0_{args.subset}",
                "path": f"{_REPO}/cache/chroma_mab_real_mem0_{args.subset}",
            },
        },
    }

    results = defaultdict(lambda: {"correct": 0, "total": 0})

    for row_idx, row in enumerate(rows):
        source = row["metadata"]["source"]
        context = row["context"]
        questions = row["questions"]
        answers = row["answers"]

        facts = parse_facts(context)
        if not facts:
            continue

        print(f"\n  Row {row_idx} ({source}): {len(facts)} facts", flush=True)

        try:
            mem = Memory.from_config(MEM0_CONFIG)
        except Exception as e:
            print(f"  Mem0 init failed ({e}), trying minimal config...", flush=True)
            try:
                mem = Memory()
            except Exception as e2:
                print(f"  Mem0 init failed completely: {e2}, skipping row", flush=True)
                continue

        user_id = f"mab_{args.subset}_{row_idx}"

        # cleanup any prior state for this user_id
        try:
            mem.delete_all(user_id=user_id)
        except Exception:
            pass

        print(f"    Adding {len(facts)} facts...", flush=True)
        t0 = time.time()
        for fi, fact in enumerate(facts):
            try:
                mem.add(fact, user_id=user_id)
            except Exception as e:
                if fi == 0:
                    print(f"    Add error: {e}", flush=True)
            if (fi + 1) % 200 == 0:
                elapsed = time.time() - t0
                rate = (fi + 1) / elapsed
                eta = (len(facts) - (fi + 1)) / max(rate, 1e-6)
                print(f"    Added {fi+1}/{len(facts)}  rate={rate:.1f}/s  ETA={eta/60:.0f}min", flush=True)
            time.sleep(0.05)
        print(f"    Populate done in {(time.time()-t0)/60:.1f}min", flush=True)

        correct = 0
        for qi, (question, gt) in enumerate(zip(questions, answers)):
            if not question or not question.strip():
                continue
            try:
                try:
                    sr = mem.search(query=question, filters={"user_id": user_id}, limit=10)
                except (TypeError, ValueError):
                    sr = mem.search(question, user_id=user_id, limit=10)
                if isinstance(sr, dict) and "results" in sr:
                    mem_texts = [r.get("memory", r.get("text", "")) for r in sr["results"][:10]]
                elif isinstance(sr, list):
                    mem_texts = [r.get("memory", r.get("text", str(r))) for r in sr[:10]]
                else:
                    mem_texts = [str(sr)]
            except Exception as e:
                print(f"    Search error: {e}", flush=True)
                mem_texts = []

            ans = generate_answer(question, mem_texts)
            is_correct = subem(ans, gt)
            correct += int(is_correct)
            time.sleep(0.2)

        results[source]["correct"] += correct
        results[source]["total"] += len(questions)

        tc = sum(r["correct"] for r in results.values())
        tn = sum(r["total"] for r in results.values())
        print(f"    {correct}/{len(questions)} = {correct/max(len(questions),1)*100:.0f}%  "
              f"(running: {tc}/{tn} = {tc/max(tn,1)*100:.1f}%)", flush=True)

        try:
            mem.delete_all(user_id=user_id)
        except Exception:
            pass

    tc = sum(r["correct"] for r in results.values())
    tn = sum(r["total"] for r in results.values())

    print(f"\n{'='*60}", flush=True)
    print(f"  Real Mem0 on MAB CR ({args.subset})", flush=True)
    print(f"{'='*60}\n", flush=True)
    if tn > 0:
        print(f"  Overall: {tc}/{tn} = {tc/tn*100:.1f}%", flush=True)
    for source, r in sorted(results.items()):
        n = r["total"]
        c = r["correct"]
        if n > 0:
            print(f"  {source}: {c}/{n} = {c/n*100:.1f}%", flush=True)

    out_path = Path(f"{_REPO}/results/mab/mab_real_mem0_{args.subset}.json")
    with open(out_path, "w") as f:
        json.dump({
            "subset": args.subset,
            "overall": {"correct": tc, "total": tn, "accuracy": tc / max(tn, 1)},
            "per_source": {k: dict(v) for k, v in results.items()},
        }, f, indent=2)
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
