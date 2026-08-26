#!/usr/bin/env python3
"""
Graphiti baseline on ValidMem v1.1.

Graphiti is a temporal knowledge graph memory system by Zep that:
  - Extracts entities and relationships from episodes using LLM
  - Builds a Neo4j knowledge graph with temporal edge tracking
  - Automatically invalidates contradicted facts (temporal edge invalidation)
  - Supports hybrid search (fulltext + embedding + graph proximity)

Protocol per case:
  1. Clear the Neo4j graph (fresh start per case).
  2. Add all memories for the case's pool as episodes with timestamps.
  3. Search with the query; collect top-10 facts from edges + nodes.
  4. Generate an answer using the retrieved facts.
  5. Judge correctness using eval_validmem.judge_correct.

Neo4j:     bolt://localhost:7687  (user neo4j; password from $NEO4J_PASSWORD)
LLM:       Internal GPT-4o-mini gateway (gpt-4o-mini)
Embedder:  Local sentence-transformers (facebook/contriever-msmarco)

Usage:
  python3 eval_validmem_graphiti.py          # Run all 466 cases
  python3 eval_validmem_graphiti.py --resume  # Resume from checkpoint
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import asyncio
import json
import logging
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
logging.getLogger('graphiti_core').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.ERROR)

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer

# ── Graphiti imports ──
from graphiti_core import Graphiti
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.utils.maintenance.graph_data_operations import clear_data
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
from graphiti_core.utils.bulk_utils import RawEpisode

# ── Reuse judge from existing eval ──
sys.path.insert(0, f"{_REPO}/code/eval")
sys.path.insert(0, f"{_REPO}/code/spot_check")
import eval_validmem as em
from llm_adapter import call as llm_call

# ── Constants ──
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")

LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem.json")
RESULTS_DIR = Path(f"{_REPO}/results/validmem")
RESULT_FILE = RESULTS_DIR / "graphiti_baseline_results.json"
JUDGE_CACHE = Path(f"{_REPO}/results/validmem/graphiti_judge_cache.json")

TOP_K = 10
IRRELEVANT_NOISE_K = 15
GROUP_ID = "validmem"

random.seed(42)

# ── Override judge cache path ──
em.JUDGE_CACHE = JUDGE_CACHE
em._judge_cache_global = None


# ═══════════════════════════════════════════════════════════════════════
#  Custom LLM Client: uses chat.completions with JSON mode
#  (the gateway doesn't support the OpenAI Responses API)
# ═══════════════════════════════════════════════════════════════════════

class ChatCompletionsOpenAIClient(OpenAIClient):
    """Override structured completion to use chat.completions + JSON mode
    instead of the Responses API (client.responses.parse) which the
    internal gateway does not support."""

    async def _create_structured_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
        response_model: type[BaseModel],
        reasoning: str | None = None,
        verbosity: str | None = None,
    ):
        schema = response_model.model_json_schema()
        schema_str = json.dumps(schema, indent=2)
        schema_instruction = (
            f"You must respond with valid JSON that conforms to this schema:\n"
            f"{schema_str}\n"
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
            model=model,
            messages=augmented_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        return response

    def _handle_structured_response(self, response: Any) -> tuple[dict[str, Any], int, int]:
        content = response.choices[0].message.content or "{}"
        input_tokens = 0
        output_tokens = 0
        if hasattr(response, "usage") and response.usage:
            input_tokens = getattr(response.usage, "prompt_tokens", 0) or 0
            output_tokens = getattr(response.usage, "completion_tokens", 0) or 0
        return json.loads(content), input_tokens, output_tokens


# ═══════════════════════════════════════════════════════════════════════
#  Custom Embedder: sentence-transformers (contriever-msmarco, 768-dim)
# ═══════════════════════════════════════════════════════════════════════

class ContrieverEmbedderConfig(EmbedderConfig):
    embedding_dim: int = 768

class ContrieverEmbedder(EmbedderClient):
    def __init__(self):
        self.config = ContrieverEmbedderConfig(embedding_dim=768)
        self._model = SentenceTransformer("facebook/contriever-msmarco")

    async def create(self, input_data=None, **kwargs) -> list[float]:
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

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        embs = self._model.encode(input_data_list, normalize_embeddings=True,
                                   show_progress_bar=False, batch_size=128)
        return [e.tolist() for e in embs]


# ═══════════════════════════════════════════════════════════════════════
#  Custom Cross-Encoder: no-op (preserves original ordering)
# ═══════════════════════════════════════════════════════════════════════

class SimpleCrossEncoder(CrossEncoderClient):
    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        return [(p, 1.0 - i * 0.001) for i, p in enumerate(passages)]


# ═══════════════════════════════════════════════════════════════════════
#  Answer generation
# ═══════════════════════════════════════════════════════════════════════

def generate_answer(ctx_facts, question):
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    msgs = [
        {"role": "user",
         "content": f"Memory facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"},
    ]
    system = ("Answer the user's question using the provided memory facts. "
              "If facts conflict, prefer the newer one. If no fact applies or the "
              "relevant info is expired/outdated, say so concisely. Keep the answer short.")
    return llm_call("old", msgs, system=system, max_tokens=80, temperature=0.0)


# ═══════════════════════════════════════════════════════════════════════
#  Graphiti helpers
# ═══════════════════════════════════════════════════════════════════════

def day_to_datetime(day: int) -> datetime:
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return base + timedelta(days=day)


async def init_graphiti():
    llm_config = LLMConfig(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        small_model=LLM_MODEL,
    )
    llm_client = ChatCompletionsOpenAIClient(config=llm_config)
    embedder = ContrieverEmbedder()
    cross_encoder = SimpleCrossEncoder()

    g = Graphiti(
        uri=NEO4J_URI,
        user=NEO4J_USER,
        password=NEO4J_PASSWORD,
        llm_client=llm_client,
        embedder=embedder,
        cross_encoder=cross_encoder,
    )
    await g.build_indices_and_constraints()
    return g


async def clear_graph(graphiti_instance):
    await clear_data(graphiti_instance.driver)


async def add_memories(graphiti_instance, mems, group_id=GROUP_ID):
    """Add memories as Graphiti episodes with timestamps.

    Each fact is wrapped as 'User: <fact>' with EpisodeType.message to ensure
    the LLM extracts both a 'User' entity and the fact's subject entity,
    enabling RELATES_TO edge creation.
    """
    sorted_mems = sorted(mems, key=lambda m: int(m.get("created_day", 0)))
    for mem in sorted_mems:
        ref_time = day_to_datetime(int(mem.get("created_day", 0)))
        body = f"User: {mem['description']}"
        name = mem.get("mem_id", "memory")
        try:
            await graphiti_instance.add_episode(
                name=name,
                episode_body=body,
                source_description="user memory fact",
                reference_time=ref_time,
                source=EpisodeType.message,
                group_id=group_id,
            )
        except Exception as e:
            print(f"    Warning: add_episode failed for {name}: {e}")


async def search_graphiti(graphiti_instance, query, group_id=GROUP_ID, top_k=TOP_K):
    """Search Graphiti using combined hybrid search and return fact strings."""
    try:
        results = await graphiti_instance.search_(
            query=query,
            config=COMBINED_HYBRID_SEARCH_RRF,
            group_ids=[group_id],
        )
        facts = []
        # Edges first (primary facts with temporal metadata)
        for edge in (results.edges or []):
            fact_text = edge.fact if hasattr(edge, 'fact') and edge.fact else edge.name
            if fact_text and fact_text not in facts:
                facts.append(fact_text)
        # Then node summaries (may have consolidated info)
        for node in (results.nodes or []):
            if hasattr(node, 'summary') and node.summary:
                if hasattr(node, 'name') and node.name == 'User':
                    continue
                if node.summary not in facts:
                    facts.append(node.summary)
        return facts[:top_k]
    except Exception as e:
        print(f"    Warning: search failed: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════════
#  Evaluation
# ═══════════════════════════════════════════════════════════════════════

CASE_TIMEOUT = 300  # 5 minutes max per case


async def evaluate_case_with_timeout(graphiti_instance, case, memories_by_id, all_mem_ids):
    """Wrapper with timeout for evaluate_case."""
    try:
        return await asyncio.wait_for(
            evaluate_case(graphiti_instance, case, memories_by_id, all_mem_ids),
            timeout=CASE_TIMEOUT,
        )
    except asyncio.TimeoutError:
        print(f"    TIMEOUT after {CASE_TIMEOUT}s for {case['id']}")
        return {
            "id": case["id"],
            "part": case["part"],
            "subcategory": case.get("subcategory", ""),
            "query": case["query"],
            "expected": case["expected_answer"],
            "answer": "",
            "correct": False,
            "keyword": "",
            "retrieved_facts": [],
            "n_pool": 0,
            "error": f"timeout after {CASE_TIMEOUT}s",
        }


async def evaluate_case(graphiti_instance, case, memories_by_id, all_mem_ids):
    cd = int(case["current_day"])
    query = case["query"]
    expected = case["expected_answer"]

    # Build memory pool (same protocol as other baselines)
    gt = set(case.get("ground_truth", []))
    sup_dc = set(case.get("superseded_decoys", []))
    exp_dc = set(case.get("expired_decoys", []))
    irr_dc = set(case.get("irrelevant_decoys", []))
    pool = set(gt | sup_dc | exp_dc | irr_dc)
    others = [m for m in all_mem_ids if m not in pool]
    random.shuffle(others)
    pool |= set(others[:IRRELEVANT_NOISE_K])

    mems = []
    for mid in pool:
        if mid in memories_by_id:
            mems.append(memories_by_id[mid])
    if not mems:
        return None

    # 1. Clear graph
    await clear_graph(graphiti_instance)

    # 2. Add memories as episodes
    await add_memories(graphiti_instance, mems)

    # 3. Search
    facts = await search_graphiti(graphiti_instance, query)

    # 4. Generate answer
    if facts:
        ans = generate_answer(facts, query)
    else:
        ans = generate_answer([m["description"] for m in mems[:TOP_K]], query)

    # 5. Judge
    ok, kw = em.judge_correct(ans, expected, case.get("wrong_answers", []), case)

    return {
        "id": case["id"],
        "part": case["part"],
        "subcategory": case.get("subcategory", ""),
        "query": query,
        "expected": expected,
        "answer": ans,
        "correct": ok,
        "keyword": kw,
        "retrieved_facts": facts[:TOP_K],
        "n_pool": len(mems),
    }


def _save_results(data, results, correct, total, part_stats, partial=False):
    acc = 100 * correct / total if total else 0
    out = {
        "method": "graphiti",
        "dataset_version": data.get("version", "v1.1"),
        "partial": partial,
        "total_cases": total,
        "correct": correct,
        "accuracy_pct": round(acc, 2),
        "per_part": {},
        "per_case": results,
    }
    for p in "ABC":
        c, n = part_stats[p]
        out["per_part"][p] = {"correct": c, "n": n,
                              "pct": round(100*c/n, 2) if n else 0}
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


def load_checkpoint():
    """Load existing results for resume."""
    if RESULT_FILE.exists():
        try:
            with open(RESULT_FILE) as f:
                saved = json.load(f)
            if saved.get("partial") and saved.get("per_case"):
                return saved
        except Exception:
            pass
    return None


async def run():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    all_mem_ids = list(memories_by_id.keys())
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} cases")

    # Check for resume
    resume = "--resume" in sys.argv
    start_idx = 0
    results = []
    correct = 0
    total = 0
    part_stats = {"A": [0, 0], "B": [0, 0], "C": [0, 0]}

    if resume:
        checkpoint = load_checkpoint()
        if checkpoint and checkpoint.get("per_case"):
            results = checkpoint["per_case"]
            completed_ids = {r["id"] for r in results}
            start_idx = len(results)
            for r in results:
                total += 1
                if r.get("correct"):
                    correct += 1
                p = r.get("part", "")
                if p in part_stats:
                    part_stats[p][1] += 1
                    if r.get("correct"):
                        part_stats[p][0] += 1
            print(f"Resuming from case {start_idx} (acc so far: {100*correct/total:.1f}%)")

    # Initialize Graphiti
    print("Initializing Graphiti...")
    g = await init_graphiti()
    print("Graphiti initialized.")

    t_start = time.time()

    MAX_CASES = int(os.environ.get("GRAPHITI_MAX_CASES", len(cases)))
    end_idx = min(start_idx + MAX_CASES, len(cases))
    print(f"Running cases {start_idx} to {end_idx} ({end_idx - start_idx} cases)")
    for ci in range(start_idx, end_idx):
        case = cases[ci]
        t0 = time.time()
        part = case["part"]

        try:
            r = await evaluate_case_with_timeout(g, case, memories_by_id, all_mem_ids)
        except Exception as e:
            print(f"  [{ci+1}/{len(cases)}] {case['id']} EXCEPTION: {e}")
            traceback.print_exc()
            r = {
                "id": case["id"], "part": part,
                "subcategory": case.get("subcategory", ""),
                "query": case["query"], "expected": case["expected_answer"],
                "answer": "", "correct": False, "keyword": "",
                "retrieved_facts": [], "n_pool": 0, "error": str(e),
            }

        results.append(r)
        total += 1
        if r and r.get("correct"):
            correct += 1
        if part in part_stats:
            part_stats[part][1] += 1
            if r and r.get("correct"):
                part_stats[part][0] += 1

        dt = time.time() - t0
        acc = 100.0 * correct / total if total else 0
        print(f"  [{ci+1}/{len(cases)}] {case['id']} part={part} "
              f"ok={r.get('correct') if r else '?'} "
              f"acc={acc:.1f}% ({correct}/{total}) "
              f"dt={dt:.1f}s")

        # Save checkpoint every 5 cases
        if (ci + 1) % 5 == 0:
            _save_results(data, results, correct, total, part_stats, partial=True)
            em.save_judge_cache()

    elapsed = time.time() - t_start
    _save_results(data, results, correct, total, part_stats, partial=False)
    em.save_judge_cache()

    await g.close()

    # Print summary
    print(f"\n{'='*60}")
    print(f"Graphiti Baseline -- ValidMem v1.1")
    print(f"{'='*60}")
    print(f"Total cases: {total}, Correct: {correct}, Accuracy: {100*correct/total:.2f}%")
    print(f"Time: {elapsed:.1f}s ({elapsed/total:.1f}s/case)")
    print()

    print(f"{'Part':<8} {'n':>4}  {'Acc':>7}")
    for p in "ABC":
        c, n = part_stats[p]
        pct = 100*c/n if n else 0
        print(f"{p:<8} {n:>4}  {pct:>6.1f}%")
    print()

    acc_pct = 100 * correct / total if total else 0
    print(f"{'Method':<20} | {'Accuracy':>8} | {'n':>4}")
    print(f"{'-'*20}-+-{'-'*8}-+-{'-'*4}")
    print(f"{'Config A (Contriever)':<20} | {'66.95%':>8} | {'466':>4}")
    print(f"{'Graphiti':<20} | {f'{acc_pct:.2f}%':>8} | {total:>4}")
    print(f"{'Config D (FSM)':<20} | {'77.90%':>8} | {'466':>4}")


if __name__ == "__main__":
    asyncio.run(run())
