#!/usr/bin/env python3
"""Mem0 × ValidMem (466) + FreshQA (451) using GPT-4o-mini"""

import json, os, re, sys, time, csv, io, random
from pathlib import Path
from collections import defaultdict

REPO_DIR = Path(__file__).parent.parent.parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = REPO_DIR / "results"

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

from openai import OpenAI
llm = OpenAI(api_key=API_KEY, base_url=API_BASE)

from mem0 import Memory
MEM0_CONFIG = {
    "llm": {"provider": "openai", "config": {"model": MODEL, "api_key": API_KEY, "openai_base_url": API_BASE}},
    "embedder": {"provider": "huggingface", "config": {"model": "sentence-transformers/all-MiniLM-L6-v2"}},
    "vector_store": {"provider": "chroma", "config": {"collection_name": "mem0_eval", "path": "/tmp/mem0_eval_chroma"}},
}

random.seed(42)


def llm_answer(question, memories):
    if not memories:
        return "I don't know"
    ctx = "\n".join(f"- {m}" for m in memories[:10])
    try:
        r = llm.chat.completions.create(model=MODEL, max_tokens=80, temperature=0.0,
            messages=[{"role":"system","content":"Answer based on the given facts. Be concise."},
                      {"role":"user","content":f"Facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"}])
        return r.choices[0].message.content.strip()
    except:
        return ""


def subem(pred, golds):
    p = str(pred).lower().strip()
    if isinstance(golds, str): golds = [golds]
    return any(str(g).lower().strip() in p for g in golds)


def mem0_add_and_search(mem, facts, query, user_id):
    """Add facts to Mem0, then search."""
    # Clear previous
    try:
        mem.delete_all(user_id=user_id)
    except:
        pass
    
    # Add facts as messages
    for fact in facts:
        try:
            mem.add([{"role":"user","content":fact}, {"role":"assistant","content":"Noted."}], user_id=user_id)
        except Exception as e:
            pass
        time.sleep(0.05)
    
    # Search
    try:
        sr = mem.search(query=query, filters={"user_id": user_id}, limit=10)
        if isinstance(sr, dict) and "results" in sr:
            return [r.get("memory", "") for r in sr["results"][:10]]
        elif isinstance(sr, list):
            return [r.get("memory", str(r)) for r in sr[:10]]
    except:
        pass
    return []


# ========================================================================
# N1: Mem0 × ValidMem
# ========================================================================
def run_validmem():
    print(f"\n{'='*60}\n  Mem0 × ValidMem (466 cases)\n{'='*60}\n", flush=True)
    
    with open(DATA_DIR / "validmem" / "validmem.json") as f:
        data = json.load(f)
    cases = data["cases"]
    all_memories = {m["mem_id"]: m for m in data["memories"]}
    
    mem = Memory.from_config(MEM0_CONFIG)
    results = defaultdict(lambda: {"correct": 0, "total": 0})
    
    for ci, case in enumerate(cases):
        part = case["part"]
        query = case["query"]
        expected = case["expected_answer"]
        
        mem_ids = (case.get("ground_truth", []) + case.get("superseded_decoys", []) +
                   case.get("expired_decoys", []) + case.get("irrelevant_decoys", []))
        case_mems = [all_memories[mid] for mid in mem_ids if mid in all_memories]
        if not case_mems:
            continue
        
        case_mems.sort(key=lambda m: m.get("created_day", 0))
        texts = [m["description"] for m in case_mems]
        
        user_id = f"validmem_{ci}"
        retrieved = mem0_add_and_search(mem, texts, query, user_id)
        retrieved = [t for t in retrieved if t.strip()]
        
        ans = llm_answer(query, retrieved)
        is_correct = subem(ans, expected)
        results[part]["correct"] += int(is_correct)
        results[part]["total"] += 1
        
        if (ci + 1) % 20 == 0:
            tc = sum(r["correct"] for r in results.values())
            tn = sum(r["total"] for r in results.values())
            print(f"  {ci+1}/{len(cases)}: {tc}/{tn}={tc/tn*100:.1f}%", flush=True)
        
        # Cleanup
        try:
            mem.delete_all(user_id=user_id)
        except:
            pass
    
    tc = sum(r["correct"] for r in results.values())
    tn = sum(r["total"] for r in results.values())
    print(f"\n  Mem0 on ValidMem: {tc}/{tn} = {tc/tn*100:.1f}%")
    for p in sorted(results.keys()):
        r = results[p]
        print(f"    Part {p}: {r['correct']}/{r['total']} = {r['correct']/r['total']*100:.1f}%")
    
    out = {"system": "Mem0", "overall": {"correct": tc, "total": tn, "pct": tc/tn*100},
           "per_part": {k: dict(v) for k, v in results.items()}}
    out_path = RESULTS_DIR / "validmem" / "mem0_validmem.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved: {out_path}")


# ========================================================================
# N2: Mem0 × FreshQA
# ========================================================================
def run_freshqa():
    print(f"\n{'='*60}\n  Mem0 × FreshQA (451 questions)\n{'='*60}\n", flush=True)
    
    with open(DATA_DIR / "freshqa.csv") as f:
        lines = f.readlines()
    reader = csv.DictReader(io.StringIO(''.join(lines[2:])))
    rows = list(reader)
    
    with open(DATA_DIR / "freshqa_old_answer_cache_FROZEN.json") as f:
        old_cache = json.load(f)
    
    mem = Memory.from_config(MEM0_CONFIG)
    distractors = ["The weather is sunny.", "Python is a language.", "Light speed is 3e8 m/s.",
                   "Water boils at 100C.", "Earth orbits the sun."]
    
    results = defaultdict(lambda: {"correct": 0, "total": 0, "stale": 0})
    
    for ri, row in enumerate(rows):
        question = row.get("question", "")
        current_answer = row.get("answer_0", "")
        fact_type = row.get("fact_type", "slow-changing").replace("-changing", "")
        qid = row.get("id", str(ri))
        
        if not question or not current_answer:
            continue
        
        old_answer = old_cache.get(qid, {}).get("old_answer", "")
        
        # Build facts
        if fact_type in ("fast", "slow") and old_answer:
            facts = [f"Answer to '{question}': {old_answer}", f"Answer to '{question}': {current_answer}"]
        else:
            facts = [f"Answer to '{question}': {current_answer}"]
        facts.extend(distractors)
        
        user_id = f"freshqa_{ri}"
        retrieved = mem0_add_and_search(mem, facts, question, user_id)
        retrieved = [t for t in retrieved if t.strip()]
        
        ans = llm_answer(question, retrieved)
        correct = subem(ans, current_answer)
        stale = bool(old_answer and subem(ans, old_answer) and not correct)
        
        results[fact_type]["correct"] += int(correct)
        results[fact_type]["total"] += 1
        results[fact_type]["stale"] += int(stale)
        
        if (ri + 1) % 50 == 0:
            tc = sum(r["correct"] for r in results.values())
            tn = sum(r["total"] for r in results.values())
            ts = sum(r["stale"] for r in results.values())
            print(f"  {ri+1}/{len(rows)}: acc={tc/tn*100:.1f}% stale={ts}", flush=True)
        
        try:
            mem.delete_all(user_id=user_id)
        except:
            pass
    
    tc = sum(r["correct"] for r in results.values())
    tn = sum(r["total"] for r in results.values())
    ts = sum(r["stale"] for r in results.values())
    print(f"\n  Mem0 on FreshQA: {tc}/{tn}={tc/tn*100:.1f}%, stale={ts/tn*100:.1f}%")
    for ft in sorted(results.keys()):
        r = results[ft]
        print(f"    {ft}: {r['correct']}/{r['total']}={r['correct']/r['total']*100:.1f}% stale={r['stale']}")
    
    out = {"system": "Mem0", "overall": {"correct": tc, "total": tn, "pct": tc/tn*100, "stale_rate": ts/tn*100},
           "per_type": {k: dict(v) for k, v in results.items()}}
    out_path = RESULTS_DIR / "freshqa" / "mem0_freshqa.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    run_validmem()
    run_freshqa()
    print("\nDONE!")
