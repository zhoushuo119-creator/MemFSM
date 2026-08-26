#!/usr/bin/env python3
"""
Graphiti head-to-head on ValidMem Part C (n=100).

Uses bge-small-zh-v1.5 (512-dim) as local embedder since HuggingFace is blocked.
Neo4j: bolt://localhost:7687  (user neo4j; password from $NEO4J_PASSWORD)
LLM: Internal GPT-4o-mini gateway (gpt-4o-mini)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import asyncio
import json
import os
import random
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

warnings.filterwarnings('ignore')
os.environ['TRANSFORMERS_VERBOSITY'] = 'error'

import logging
logging.getLogger('graphiti_core').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.ERROR)

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

from graphiti_core import Graphiti
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF

sys.path.insert(0, f"{_REPO}/code/eval")
sys.path.insert(0, f"{_REPO}/code/spot_check")
import eval_validmem as em
from llm_adapter import call as llm_call

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem.json")
RESULTS_DIR = Path(f"{_REPO}/results/graphiti")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULT_FILE = RESULTS_DIR / "graphiti_validmem_partC.json"
JUDGE_CACHE = Path(f"{_REPO}/results/validmem/graphiti_judge_cache.json")

TOP_K = 10
IRRELEVANT_NOISE_K = 15
GROUP_ID = "validmem_partc"
CASE_TIMEOUT = 300

random.seed(42)
em.JUDGE_CACHE = JUDGE_CACHE
em._judge_cache_global = None


class ChatCompletionsOpenAIClient(OpenAIClient):
    async def _create_structured_completion(
        self, model, messages, temperature, max_tokens, response_model,
        reasoning=None, verbosity=None,
    ):
        schema = response_model.model_json_schema()
        schema_instruction = (
            f"You must respond with valid JSON that conforms to this schema:\n"
            f"{json.dumps(schema, indent=2)}\n"
            f"Output ONLY the JSON object, no extra text."
        )
        augmented_messages = []
        has_system = False
        for msg in messages:
            if msg.get("role") == "system":
                has_system = True
                augmented_messages.append({
                    "role": "system",
                    "content": msg["content"] + "\n\n" + schema_instruction,
                })
            else:
                augmented_messages.append(msg)
        if not has_system:
            augmented_messages.insert(0, {"role": "system", "content": schema_instruction})

        response = await self.client.chat.completions.create(
            model=model, messages=augmented_messages,
            temperature=temperature, max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return response

    def _handle_structured_response(self, response):
        content = response.choices[0].message.content or "{}"
        input_tokens = 0
        output_tokens = 0
        if hasattr(response, "usage") and response.usage:
            input_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
            output_tokens = getattr(response.usage, "completion_tokens", 0) or 0
        return json.loads(content), input_tokens, output_tokens


class BgeEmbedderConfig(EmbedderConfig):
    embedding_dim: int = 512

class BgeEmbedder(EmbedderClient):
    def __init__(self):
        self.config = BgeEmbedderConfig(embedding_dim=512)
        self._model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

    async def create(self, input_data=None, **kwargs):
        if input_data is None:
            input_data = kwargs.get('input', '')
        if isinstance(input_data, str):
            texts = [input_data]
        elif isinstance(input_data, list) and input_data and isinstance(input_data[0], str):
            texts = input_data
        else:
            texts = [str(input_data)]
        emb = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return emb[0].tolist()

    async def create_batch(self, input_data_list):
        embs = self._model.encode(input_data_list, normalize_embeddings=True,
                                   show_progress_bar=False, batch_size=128)
        return [e.tolist() for e in embs]


class SimpleCrossEncoder(CrossEncoderClient):
    async def rank(self, query, passages):
        return [(p, 1.0 - i * 0.001) for i, p in enumerate(passages)]


def generate_answer(ctx_facts, question):
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    msgs = [{"role": "user",
             "content": f"Memory facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"}]
    system = ("Answer the user's question using the provided memory facts. "
              "If facts conflict, prefer the newer one. If no fact applies or the "
              "relevant info is expired/outdated, say so concisely. Keep the answer short.")
    return llm_call("old", msgs, system=system, max_tokens=80, temperature=0.0)


def day_to_datetime(day):
    return datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)


async def init_graphiti():
    llm_config = LLMConfig(
        api_key=LLM_API_KEY, base_url=LLM_BASE_URL,
        model=LLM_MODEL, small_model=LLM_MODEL,
    )
    llm_client = ChatCompletionsOpenAIClient(config=llm_config)
    embedder = BgeEmbedder()
    cross_encoder = SimpleCrossEncoder()
    g = Graphiti(
        uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD,
        llm_client=llm_client, embedder=embedder, cross_encoder=cross_encoder,
    )
    await g.build_indices_and_constraints()
    return g


async def clear_graph(g):
    await clear_data(g.driver)


async def add_memories(g, mems):
    sorted_mems = sorted(mems, key=lambda m: int(m.get("created_day", 0)))
    for mem in sorted_mems:
        ref_time = day_to_datetime(int(mem.get("created_day", 0)))
        body = f"User: {mem['description']}"
        name = mem.get("mem_id", "memory")
        for attempt in range(5):
            try:
                await g.add_episode(
                    name=name, episode_body=body,
                    source_description="user memory fact",
                    reference_time=ref_time,
                    source=EpisodeType.message,
                    group_id=GROUP_ID,
                )
                break
            except Exception as e:
                if "rate" in str(e).lower() and attempt < 4:
                    await asyncio.sleep(3 * (attempt + 1))
                    continue
                print(f"    Warning: add_episode failed for {name}: {e}")
                break


async def search_graphiti(g, query, top_k=TOP_K):
    for attempt in range(3):
        try:
            results = await g.search_(
                query=query, config=COMBINED_HYBRID_SEARCH_RRF,
                group_ids=[GROUP_ID],
            )
            facts = []
            for edge in (results.edges or []):
                fact_text = edge.fact if hasattr(edge, 'fact') and edge.fact else edge.name
                if fact_text and fact_text not in facts:
                    facts.append(fact_text)
            for node in (results.nodes or []):
                if hasattr(node, 'summary') and node.summary:
                    if hasattr(node, 'name') and node.name == 'User':
                        continue
                    if node.summary not in facts:
                        facts.append(node.summary)
            return facts[:top_k]
        except Exception as e:
            if "rate" in str(e).lower() and attempt < 2:
                await asyncio.sleep(3 * (attempt + 1))
                continue
            print(f"    Warning: search failed: {e}")
            return []


async def evaluate_case(g, case, memories_by_id, all_mem_ids):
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

    mems = [memories_by_id[mid] for mid in pool if mid in memories_by_id]
    if not mems:
        return None

    await clear_graph(g)
    await add_memories(g, mems)
    facts = await search_graphiti(g, query)

    if facts:
        ans = generate_answer(facts, query)
    else:
        ans = generate_answer([m["description"] for m in mems[:TOP_K]], query)

    ok, kw = em.judge_correct(ans, expected, case.get("wrong_answers", []), case)

    return {
        "id": case["id"],
        "part": case["part"],
        "subcategory": case.get("subcategory", ""),
        "domain": case.get("domain", ""),
        "query": query,
        "expected": expected,
        "answer": ans,
        "correct": ok,
        "keyword": kw,
        "retrieved_facts": facts[:TOP_K],
        "n_pool": len(mems),
    }


async def run():
    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    all_mem_ids = list(memories_by_id.keys())
    cases = [c for c in data["cases"] if c["part"] == "C"]
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} Part C cases")

    subcats = {}
    for c in cases:
        sc = c.get("subcategory", "unknown")
        subcats[sc] = subcats.get(sc, 0) + 1
    print(f"Subcategories: {subcats}")

    # Resume support
    start_idx = 0
    results = []
    if "--resume" in sys.argv and RESULT_FILE.exists():
        try:
            saved = json.load(open(RESULT_FILE))
            if saved.get("partial") and saved.get("per_case"):
                results = saved["per_case"]
                done_ids = {r["id"] for r in results}
                cases = [c for c in cases if c["id"] not in done_ids] + \
                        [c for c in data["cases"] if c["part"] == "C" and c["id"] in done_ids]
                cases = [c for c in data["cases"] if c["part"] == "C"]
                remaining = [c for c in cases if c["id"] not in done_ids]
                cases = remaining
                print(f"Resuming: {len(results)} done, {len(cases)} remaining")
        except Exception:
            pass

    print("Initializing Graphiti...")
    g = await init_graphiti()
    print("Graphiti initialized.")

    t_start = time.time()
    correct = sum(1 for r in results if r.get("correct"))
    total = len(results)

    for ci, case in enumerate(cases):
        t0 = time.time()
        try:
            r = await asyncio.wait_for(
                evaluate_case(g, case, memories_by_id, all_mem_ids),
                timeout=CASE_TIMEOUT,
            )
        except asyncio.TimeoutError:
            print(f"    TIMEOUT for {case['id']}")
            r = {
                "id": case["id"], "part": "C",
                "subcategory": case.get("subcategory", ""),
                "domain": case.get("domain", ""),
                "query": case["query"], "expected": case["expected_answer"],
                "answer": "", "correct": False, "keyword": "",
                "retrieved_facts": [], "n_pool": 0, "error": "timeout",
            }
        except Exception as e:
            print(f"    EXCEPTION for {case['id']}: {e}")
            traceback.print_exc()
            r = {
                "id": case["id"], "part": "C",
                "subcategory": case.get("subcategory", ""),
                "domain": case.get("domain", ""),
                "query": case["query"], "expected": case["expected_answer"],
                "answer": "", "correct": False, "keyword": "",
                "retrieved_facts": [], "n_pool": 0, "error": str(e),
            }

        results.append(r)
        total += 1
        if r and r.get("correct"):
            correct += 1

        dt = time.time() - t0
        acc = 100.0 * correct / total if total else 0
        print(f"  [{ci+1}/{len(cases)}] {case['id']} subcat={r.get('subcategory','')} "
              f"ok={r.get('correct')} acc={acc:.1f}% ({correct}/{total}) dt={dt:.1f}s",
              flush=True)

        if (ci + 1) % 5 == 0:
            _save(data, results, correct, total, partial=True)
            em.save_judge_cache()

    elapsed = time.time() - t_start
    _save(data, results, correct, total, partial=False)
    em.save_judge_cache()
    await g.close()

    # Summary
    by_subcat = {}
    for r in results:
        sc = r.get("subcategory", "unknown")
        if sc not in by_subcat:
            by_subcat[sc] = {"n": 0, "correct": 0}
        by_subcat[sc]["n"] += 1
        if r.get("correct"):
            by_subcat[sc]["correct"] += 1

    current_subcats = {"superseded_and_expired", "conflict_with_temporal", "superseded_but_new_expired"}
    historical_subcats = {"historical_query"}

    current_n = sum(v["n"] for k, v in by_subcat.items() if k in current_subcats)
    current_c = sum(v["correct"] for k, v in by_subcat.items() if k in current_subcats)
    hist_n = sum(v["n"] for k, v in by_subcat.items() if k in historical_subcats)
    hist_c = sum(v["correct"] for k, v in by_subcat.items() if k in historical_subcats)

    print(f"\n{'='*60}")
    print(f"Graphiti — ValidMem Part C (n={total})")
    print(f"{'='*60}")
    print(f"Overall: {correct}/{total} = {100*correct/total:.1f}%")
    print(f"  Current-intent  (n={current_n}): {100*current_c/current_n:.1f}%" if current_n else "")
    print(f"  Historical-intent (n={hist_n}): {100*hist_c/hist_n:.1f}%" if hist_n else "")
    print(f"\nBy subcategory:")
    for sc, v in sorted(by_subcat.items()):
        print(f"  {sc}: {v['correct']}/{v['n']} = {100*v['correct']/v['n']:.1f}%")
    print(f"\nTime: {elapsed:.1f}s ({elapsed/total:.1f}s/case)")

    # Comparison
    print(f"\n{'Method':<25} | {'Accuracy':>8} | {'n':>4}")
    print(f"{'-'*25}-+-{'-'*8}-+-{'-'*4}")
    print(f"{'Config A (baseline)':<25} | {'63.00%':>8} | {'100':>4}")
    print(f"{'Graphiti':<25} | {f'{100*correct/total:.2f}%':>8} | {total:>4}")
    print(f"{'Config E (FSM+Router)':<25} | {'80.00%':>8} | {'100':>4}")


def _save(data, results, correct, total, partial=False):
    by_subcat = {}
    for r in results:
        sc = r.get("subcategory", "unknown")
        if sc not in by_subcat:
            by_subcat[sc] = {"n": 0, "correct": 0}
        by_subcat[sc]["n"] += 1
        if r.get("correct"):
            by_subcat[sc]["correct"] += 1

    current_subcats = {"superseded_and_expired", "conflict_with_temporal", "superseded_but_new_expired"}
    historical_subcats = {"historical_query"}

    current_n = sum(v["n"] for k, v in by_subcat.items() if k in current_subcats)
    current_c = sum(v["correct"] for k, v in by_subcat.items() if k in current_subcats)
    hist_n = sum(v["n"] for k, v in by_subcat.items() if k in historical_subcats)
    hist_c = sum(v["correct"] for k, v in by_subcat.items() if k in historical_subcats)

    out = {
        "method": "graphiti",
        "benchmark": "ValidMem Part C",
        "dataset_version": data.get("version", "v1.1"),
        "embedder": "bge-small-zh-v1.5 (512-dim)",
        "partial": partial,
        "overall": {
            "n": total,
            "correct": correct,
            "accuracy": round(100 * correct / total, 2) if total else 0,
        },
        "by_intent": {
            "current": {
                "n": current_n,
                "correct": current_c,
                "accuracy": round(100 * current_c / current_n, 2) if current_n else 0,
            },
            "historical": {
                "n": hist_n,
                "correct": hist_c,
                "accuracy": round(100 * hist_c / hist_n, 2) if hist_n else 0,
            },
        },
        "by_subcategory": {
            sc: {"n": v["n"], "correct": v["correct"],
                 "accuracy": round(100 * v["correct"] / v["n"], 2) if v["n"] else 0}
            for sc, v in sorted(by_subcat.items())
        },
        "per_case": results,
    }
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    asyncio.run(run())
