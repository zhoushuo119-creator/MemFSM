#!/usr/bin/env python3
"""
eval_mab_fact_v5.py — Fact-level Retrieval + v5 Generate-Clean

对比四个配置：
  A. chunk-level baseline（4096 char，和论文一致）
  B. fact-level baseline（不处理冲突）
  C. fact-level + v4（删掉 superseded 后重建索引再检索）
  D. fact-level + v5（用原始索引检索，给 LLM 前过滤 superseded）

用法：
  MAB_SUBSET=6k python eval_mab_fact_v5.py
  MAB_SUBSET=32k python eval_mab_fact_v5.py
  MAB_SUBSET=262k python eval_mab_fact_v5.py
  MAB_SUBSET=all python eval_mab_fact_v5.py
"""

import json, math, os, re, sys, time, argparse
import numpy as np
from pathlib import Path
from collections import defaultdict

SCRIPT_DIR = Path(__file__).parent
RESULTS_DIR = Path(f"{_REPO}/results/mab")
RESULTS_DIR.mkdir(exist_ok=True)

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

SUBSET = os.environ.get("MAB_SUBSET", "262k")
TOP_K = 10
CONFLICT_THRESHOLD = float(os.environ.get("CONFLICT_THRESHOLD", "0.90"))

print(f"Loading Contriever...", flush=True)
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("facebook/contriever-msmarco")
def embed_fn(texts):
    embs = model.encode(texts, show_progress_bar=False)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / (norms + 1e-8)
print("  OK", flush=True)

from openai import OpenAI
llm = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)

def parse_facts(context):
    facts = []
    for line in context.split("\n"):
        m = re.match(r'^(\d+)\.\s*(.*)', line.strip())
        if m and m.group(2).strip():
            facts.append(m.group(2).strip())
    return facts

def chunk_context(context, chunk_size=4096):
    chunks = []
    for i in range(0, len(context), chunk_size):
        c = context[i:i+chunk_size].strip()
        if c:
            chunks.append(c)
    return chunks

def extract_entity(fact_text):
    verbs = ['was ', 'is ', 'has ', 'had ', 'died ', 'born ', 'plays ',
             'works ', 'lived ', 'married ', 'created ', 'founded ',
             'located ', 'known ', 'called ', 'named ', 'served ',
             'became ', 'received ', 'won ', 'made ', 'started ',
             'joined ', 'left ', 'wrote ', 'directed ', 'produced ']
    text_lower = fact_text.lower()
    for v in verbs:
        idx = text_lower.find(v)
        if idx > 0:
            return text_lower[:idx].strip()
    return text_lower[:50].strip()

def detect_conflicts_entity_aware(facts, fact_embs, threshold):
    superseded = set()
    entity_groups = defaultdict(list)
    for i, f in enumerate(facts):
        entity_groups[extract_entity(f)].append(i)
    for entity, indices in entity_groups.items():
        if len(indices) < 2:
            continue
        group_embs = fact_embs[indices]
        sim = np.dot(group_embs, group_embs.T)
        for a in range(len(indices)):
            for b in range(a + 1, len(indices)):
                if sim[a][b] > threshold and facts[indices[a]] != facts[indices[b]]:
                    superseded.add(indices[a])
    return superseded

SYSTEM_PROMPT = "You are a helpful AI assistant with memory capabilities. When facts conflict, the newer fact (with larger serial number) should be preferred. Answer concisely."

def generate_answer(question, context_items):
    ctx = "\n".join(f"- {item}" for item in context_items[:TOP_K])
    if not ctx.strip():
        ctx = "(no relevant information found)"
    try:
        resp = llm.chat.completions.create(
            model=LLM_MODEL, max_tokens=50, temperature=0.0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"ERROR: {e}"

def subem(predicted, ground_truths):
    pred = predicted.lower().strip()
    return any(str(gt).lower().strip() in pred for gt in ground_truths)

print("Loading MemoryAgentBench CR...", flush=True)
from datasets import load_dataset
dataset = load_dataset("ai-hyz/MemoryAgentBench", split="Conflict_Resolution")
if SUBSET == "all":
    rows = list(dataset)
else:
    rows = [r for r in dataset if SUBSET in r["metadata"]["source"]]
print(f"  {len(rows)} rows (subset={SUBSET})", flush=True)

print(f"\n{'='*60}\n  Fact-level v5, Subset={SUBSET}, threshold={CONFLICT_THRESHOLD}\n{'='*60}\n", flush=True)

results = defaultdict(lambda: {"chunk_base": 0, "fact_base": 0, "fact_v4": 0, "fact_v5": 0, "total": 0})

for row_idx, row in enumerate(rows):
    source = row["metadata"]["source"]
    context = row["context"]
    questions = row["questions"]
    answers = row["answers"]
    facts = parse_facts(context)
    if not facts:
        continue
    chunks = chunk_context(context)
    chunk_embs = embed_fn(chunks)
    print(f"  Row {row_idx} ({source}): encoding {len(facts)} facts...", flush=True)
    fact_embs = embed_fn(facts)
    superseded = detect_conflicts_entity_aware(facts, fact_embs, CONFLICT_THRESHOLD)
    n_superseded = len(superseded)
    active_indices = [i for i in range(len(facts)) if i not in superseded]
    active_facts = [facts[i] for i in active_indices]
    active_embs = fact_embs[active_indices] if active_indices else np.array([])
    print(f"    {len(chunks)} chunks, {len(facts)} facts, {n_superseded} superseded", flush=True)
    cc = fb = fv4 = fv5 = 0
    for q_idx, (question, gt) in enumerate(zip(questions, answers)):
        if not question or not question.strip():
            continue
        q_emb = embed_fn([question])[0]
        # A. Chunk baseline
        s = np.dot(chunk_embs, q_emb); top = np.argsort(-s)[:TOP_K]
        cc += int(subem(generate_answer(question, [chunks[i] for i in top]), gt))
        # B. Fact baseline
        s = np.dot(fact_embs, q_emb); top = np.argsort(-s)[:TOP_K]
        fb += int(subem(generate_answer(question, [facts[i] for i in top]), gt))
        # C. v4
        if len(active_embs) > 0:
            s = np.dot(active_embs, q_emb); top = np.argsort(-s)[:TOP_K]
            ctx = [active_facts[i] for i in top]
        else:
            ctx = []
        fv4 += int(subem(generate_answer(question, ctx), gt))
        # D. v5
        s = np.dot(fact_embs, q_emb); cands = np.argsort(-s)[:TOP_K + 20]
        ctx = [facts[i] for i in cands if i not in superseded][:TOP_K]
        fv5 += int(subem(generate_answer(question, ctx), gt))
        if (q_idx + 1) % 20 == 0:
            print(f"    [{q_idx+1}/{len(questions)}] chunk={cc} fact={fb} v4={fv4} v5={fv5}", flush=True)
        time.sleep(0.3)
    results[source]["chunk_base"] += cc
    results[source]["fact_base"] += fb
    results[source]["fact_v4"] += fv4
    results[source]["fact_v5"] += fv5
    results[source]["total"] += len(questions)
    print(f"  {source}: chunk={cc} fact={fb} v4={fv4} v5={fv5}", flush=True)

tc = sum(r["chunk_base"] for r in results.values())
tf = sum(r["fact_base"] for r in results.values())
t4 = sum(r["fact_v4"] for r in results.values())
t5 = sum(r["fact_v5"] for r in results.values())
tn = sum(r["total"] for r in results.values())
print(f"\n{'='*60}\n  Results: Contriever, {SUBSET}\n{'='*60}\n", flush=True)
print(f"  Chunk baseline: {tc}/{tn} = {tc/tn*100:.1f}%", flush=True)
print(f"  Fact baseline:  {tf}/{tn} = {tf/tn*100:.1f}%", flush=True)
print(f"  Fact v4:        {t4}/{tn} = {t4/tn*100:.1f}%", flush=True)
print(f"  Fact v5:        {t5}/{tn} = {t5/tn*100:.1f}%", flush=True)
print(f"\n  fact vs chunk: {(tf-tc)/tn*100:+.1f}pp", flush=True)
print(f"  v4 vs fact:    {(t4-tf)/tn*100:+.1f}pp", flush=True)
print(f"  v5 vs fact:    {(t5-tf)/tn*100:+.1f}pp", flush=True)

for source, r in sorted(results.items()):
    n = r["total"]
    print(f"    {source}: chunk={r['chunk_base']}/{n} fact={r['fact_base']}/{n} v4={r['fact_v4']}/{n} v5={r['fact_v5']}/{n}", flush=True)

out_path = RESULTS_DIR / f"mab_fact_v5_{SUBSET}.json"
with open(out_path, "w") as f:
    json.dump({"chunk_base": tc, "fact_base": tf, "fact_v4": t4, "fact_v5": t5, "n": tn,
               "encoder": "contriever", "threshold": CONFLICT_THRESHOLD,
               "per_source": {k: dict(v) for k, v in results.items()}}, f, indent=2)
print(f"\n  Saved: {out_path}", flush=True)
