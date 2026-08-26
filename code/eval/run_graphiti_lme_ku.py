#!/usr/bin/env python3
"""
run_graphiti_lme_ku.py — Graphiti × LongMemEval-KU (78 questions)

Per question:
  1. Clear/init Graphiti store under a unique group_id
  2. add_episode for each haystack fact (with date if present)
  3. search the graph for the question
  4. Concatenate retrieved nodes/edges into context
  5. Call Claude Opus (Anthropic Messages API) for the final answer
  6. Score with F1, EM, SubEM against gold answer

Neo4j: bolt://localhost:7687  (user neo4j; password from $NEO4J_PASSWORD)
Graphiti entity-extraction LLM: gpt-4o-mini (OpenAI-compatible endpoint)
Answering LLM: Claude Opus (Anthropic Messages API)
Embedder: local Contriever (offline) — HF is blocked on this box
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

# IMPORTANT: set offline flags BEFORE any sentence-transformers import
import os
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ.setdefault('TRANSFORMERS_VERBOSITY', 'error')

import asyncio
import json
import re
import sys
import time
import traceback
import warnings
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, List

warnings.filterwarnings('ignore')

import logging
logging.getLogger('graphiti_core').setLevel(logging.ERROR)
logging.getLogger('neo4j').setLevel(logging.ERROR)
logging.getLogger('httpx').setLevel(logging.ERROR)

import numpy as np
import requests

from sentence_transformers import SentenceTransformer

from graphiti_core import Graphiti
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.nodes import EpisodeType
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF


# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")

# 4o-mini for Graphiti's internal entity extraction
LLM_API_KEY = re.sub(r'[^\x20-\x7E]', '', os.environ.get(
    "LLM_API_KEY", "")).strip()
LLM_BASE_URL = os.environ.get(
    "LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
# Claude Opus for the answering LLM
OPUS_API_KEY = re.sub(r'[^\x20-\x7E]', '', os.environ.get(
    "OPUS_API_KEY", "")).strip()
OPUS_BASE_URL = os.environ.get(
    "OPUS_BASE_URL", "https://api.anthropic.com/v1/messages")
OPUS_MODEL = os.environ.get("OPUS_MODEL", "claude-opus-4-7")
LME_DATA = Path(f"{_REPO}/data/LongMemEval/data/longmemeval_s.json")
RESULTS_DIR = Path(f"{_REPO}/results/lme_ku")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RESULT_FILE = RESULTS_DIR / "graphiti_lme_ku.json"

CONTRIEVER_PATH = "facebook/contriever-msmarco"

# Must NOT collide with the running Graphiti × ValidMem job ("validmem_full")
GROUP_ID = "lme_ku_graphiti"

TOP_K = 10
QUESTION_TIMEOUT = int(os.environ.get("QUESTION_TIMEOUT", "1800"))  # 30 min default
MAX_FACTS_PER_QUESTION = int(os.environ.get("MAX_FACTS_PER_QUESTION", "300"))


# -----------------------------------------------------------------------------
# Scoring helpers (copied from run_mem0_mab_262k.py — do not import)
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Claude Opus answering
# -----------------------------------------------------------------------------

def call_opus(question: str, context: str, max_retries: int = 3) -> str:
    messages = [{
        "role": "user",
        "content": (
            "Based on the following conversation history, answer the question.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer concisely:"
        ),
    }]
    headers = {
        # Bearer for OpenAI-compatible proxies; x-api-key for the public Anthropic API.
        "Authorization": f"Bearer {OPUS_API_KEY}",
        "x-api-key": OPUS_API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPUS_MODEL,
        "max_tokens": 200,
        "messages": messages,
        "temperature": 0.0,
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(OPUS_BASE_URL, headers=headers, json=payload, timeout=90)
            if r.status_code == 200:
                for block in r.json().get("content", []):
                    if block.get("type") == "text":
                        return block["text"].strip()
                return ""
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            last_err = str(e)
        time.sleep(1.5 * (attempt + 1))
    print(f"    Opus call failed after {max_retries}: {last_err}", flush=True)
    return ""


# -----------------------------------------------------------------------------
# Local embedder (Contriever, offline) — Graphiti's EmbedderClient interface
# -----------------------------------------------------------------------------

class ContrieverEmbedderConfig(EmbedderConfig):
    embedding_dim: int = 768


class ContrieverEmbedder(EmbedderClient):
    def __init__(self, model_path: str):
        self.config = ContrieverEmbedderConfig(embedding_dim=768)
        self._model = SentenceTransformer(model_path)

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
        embs = self._model.encode(
            input_data_list, normalize_embeddings=True,
            show_progress_bar=False, batch_size=64,
        )
        return [e.tolist() for e in embs]


class SimpleCrossEncoder(CrossEncoderClient):
    async def rank(self, query, passages):
        return [(p, 1.0 - i * 0.001) for i, p in enumerate(passages)]


# -----------------------------------------------------------------------------
# Graphiti LLM client wrapper (chat-completions structured-output shim)
# Mirrors eval_graphiti_partAB.py's ChatCompletionsOpenAIClient
# -----------------------------------------------------------------------------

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


# -----------------------------------------------------------------------------
# Helpers — sessions → facts, date parsing
# -----------------------------------------------------------------------------

def parse_sessions(sessions) -> List[str]:
    """Flatten LongMemEval haystack_sessions into a list of fact strings."""
    facts: List[str] = []
    for session in sessions:
        if isinstance(session, str):
            for sent in re.split(r'[.!?]\s+', session):
                if sent.strip() and len(sent.strip()) > 10:
                    facts.append(sent.strip())
        elif isinstance(session, list):
            for turn in session:
                if isinstance(turn, dict):
                    content = turn.get("content", turn.get("text", ""))
                    if content and content.strip():
                        facts.append(content.strip())
                elif isinstance(turn, str) and turn.strip():
                    facts.append(turn.strip())
    return facts


def parse_session_date(item, default_offset_days: int = 0) -> datetime:
    """Try to extract a per-question reference date from common LME-KU fields."""
    for key in ("haystack_dates", "date", "timestamp", "created_at"):
        v = item.get(key)
        if not v:
            continue
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, str):
            for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d", "%Y/%m/%d"):
                try:
                    return datetime.strptime(v[:19], fmt).replace(tzinfo=timezone.utc)
                except Exception:
                    pass
    return datetime(2024, 1, 1, tzinfo=timezone.utc) + timedelta(days=default_offset_days)


# -----------------------------------------------------------------------------
# Graphiti operations
# -----------------------------------------------------------------------------

async def init_graphiti(embedder: ContrieverEmbedder) -> Graphiti:
    llm_config = LLMConfig(
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        model=LLM_MODEL,
        small_model=LLM_MODEL,
    )
    llm_client = ChatCompletionsOpenAIClient(config=llm_config)
    cross_encoder = SimpleCrossEncoder()
    g = Graphiti(
        uri=NEO4J_URI, user=NEO4J_USER, password=NEO4J_PASSWORD,
        llm_client=llm_client, embedder=embedder, cross_encoder=cross_encoder,
    )
    await g.build_indices_and_constraints()
    return g


async def clear_group(g: Graphiti, group_id: str):
    """Wipe just our group's nodes/edges so we don't trample other group_ids."""
    async with g.driver.session() as session:
        await session.run(
            "MATCH (n {group_id: $g}) DETACH DELETE n",
            g=group_id,
        )


async def add_facts(g: Graphiti, facts: List[str], base_time: datetime, group_id: str):
    for fi, fact in enumerate(facts):
        ref_time = base_time + timedelta(seconds=fi)
        body = fact if fact.lower().startswith(("user:", "assistant:")) else f"User: {fact}"
        for attempt in range(4):
            try:
                await g.add_episode(
                    name=f"fact_{fi}",
                    episode_body=body,
                    source_description="LME-KU haystack fact",
                    reference_time=ref_time,
                    source=EpisodeType.message,
                    group_id=group_id,
                )
                break
            except Exception as e:
                msg = str(e).lower()
                if ("rate" in msg or "timeout" in msg) and attempt < 3:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                # Give up on this fact, continue with the rest
                if attempt >= 3:
                    print(f"    add_episode failed for fact {fi}: {e}", flush=True)
                break


async def search_graph(g: Graphiti, query: str, group_id: str, top_k: int = TOP_K) -> List[str]:
    for attempt in range(3):
        try:
            results = await g.search_(
                query=query,
                config=COMBINED_HYBRID_SEARCH_RRF,
                group_ids=[group_id],
            )
            facts: List[str] = []
            for edge in (results.edges or []):
                fact_text = edge.fact if hasattr(edge, 'fact') and edge.fact else getattr(edge, 'name', None)
                if fact_text and fact_text not in facts:
                    facts.append(fact_text)
            for node in (results.nodes or []):
                summary = getattr(node, 'summary', None)
                if summary and getattr(node, 'name', '') != 'User' and summary not in facts:
                    facts.append(summary)
            return facts[:top_k]
        except Exception as e:
            if "rate" in str(e).lower() and attempt < 2:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            print(f"    search failed: {e}", flush=True)
            return []
    return []


# -----------------------------------------------------------------------------
# Per-question driver
# -----------------------------------------------------------------------------

async def evaluate_question(g: Graphiti, qi: int, item: dict) -> dict:
    question = item["question"]
    gold = item["answer"]
    sessions = item.get("haystack_sessions", [])

    facts = parse_sessions(sessions)
    if len(facts) > MAX_FACTS_PER_QUESTION:
        facts = facts[-MAX_FACTS_PER_QUESTION:]

    per_q_group = f"{GROUP_ID}_{qi}"
    base_time = parse_session_date(item, default_offset_days=qi)

    await clear_group(g, per_q_group)

    if facts:
        await add_facts(g, facts, base_time, per_q_group)
        retrieved = await search_graph(g, question, per_q_group, top_k=TOP_K)
    else:
        retrieved = []

    if retrieved:
        context = "\n".join(f"- {r}" for r in retrieved)
    else:
        # Fallback: pass the most recent raw facts so we always answer
        context = "\n".join(f"- {f}" for f in facts[-TOP_K:]) if facts else ""

    answer = call_opus(question, context)

    f1 = token_f1(answer, gold)
    em = exact_match(answer, gold)
    sem = sub_em(answer, gold)

    # Best-effort cleanup so Neo4j doesn't accumulate per-question subgraphs
    try:
        await clear_group(g, per_q_group)
    except Exception:
        pass

    return {
        "qi": qi,
        "question_id": item.get("question_id", ""),
        "question": question,
        "gold": gold,
        "answer": answer,
        "n_facts": len(facts),
        "n_retrieved": len(retrieved),
        "retrieved": retrieved,
        "f1": f1,
        "em": em,
        "subem": sem,
    }


# -----------------------------------------------------------------------------
# Persistence
# -----------------------------------------------------------------------------

def save_results(per_q: List[dict], n_total: int, partial: bool):
    if per_q:
        f1s = [r["f1"] for r in per_q]
        ems = [r["em"] for r in per_q]
        subems = [r["subem"] for r in per_q]
        overall = {
            "f1": float(np.mean(f1s)) * 100,
            "em": float(np.mean(ems)) * 100,
            "subem": float(np.mean(subems)) * 100,
        }
    else:
        overall = {"f1": 0.0, "em": 0.0, "subem": 0.0}

    out = {
        "system": "Graphiti",
        "backbone": "Claude Opus",
        "n": len(per_q),
        "n_target": n_total,
        "partial": partial,
        "overall": overall,
        "per_question": per_q,
    }
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

async def run():
    print(f"\n{'='*60}", flush=True)
    print(f"  Graphiti × LongMemEval-KU (Claude Opus)", flush=True)
    print(f"  group_id={GROUP_ID}", flush=True)
    print(f"{'='*60}\n", flush=True)

    print("Loading Contriever (offline)...", flush=True)
    embedder = ContrieverEmbedder(CONTRIEVER_PATH)
    print("  OK", flush=True)

    print(f"Loading LME-KU from {LME_DATA}...", flush=True)
    with open(LME_DATA) as f:
        all_data = json.load(f)
    ku_items = [x for x in all_data if x.get("question_type") == "knowledge-update"]
    n_total = len(ku_items)
    print(f"  {n_total} KU questions", flush=True)

    print("Initializing Graphiti...", flush=True)
    g = await init_graphiti(embedder)
    print("  OK", flush=True)

    # Make sure no leftover group data from a previous run
    try:
        await clear_group(g, GROUP_ID)
        for qi in range(n_total):
            await clear_group(g, f"{GROUP_ID}_{qi}")
    except Exception as e:
        print(f"  pre-clear warning: {e}", flush=True)

    per_q: List[dict] = []
    t_start = time.time()

    for qi, item in enumerate(ku_items):
        t0 = time.time()
        try:
            r = await asyncio.wait_for(
                evaluate_question(g, qi, item),
                timeout=QUESTION_TIMEOUT,
            )
        except asyncio.TimeoutError:
            print(f"    TIMEOUT q{qi}", flush=True)
            r = {
                "qi": qi,
                "question_id": item.get("question_id", ""),
                "question": item.get("question", ""),
                "gold": item.get("answer", ""),
                "answer": "",
                "n_facts": 0,
                "n_retrieved": 0,
                "retrieved": [],
                "f1": 0.0, "em": 0, "subem": 0,
                "error": "timeout",
            }
        except Exception as e:
            print(f"    EXCEPTION q{qi}: {e}", flush=True)
            traceback.print_exc()
            r = {
                "qi": qi,
                "question_id": item.get("question_id", ""),
                "question": item.get("question", ""),
                "gold": item.get("answer", ""),
                "answer": "",
                "n_facts": 0,
                "n_retrieved": 0,
                "retrieved": [],
                "f1": 0.0, "em": 0, "subem": 0,
                "error": str(e)[:200],
            }

        per_q.append(r)
        running_f1 = float(np.mean([x["f1"] for x in per_q])) * 100
        running_em = float(np.mean([x["em"] for x in per_q])) * 100
        running_sub = float(np.mean([x["subem"] for x in per_q])) * 100
        dt = time.time() - t0
        print(
            f"  Q{qi+1}/{n_total}: f1={r['f1']:.3f} em={r['em']} subem={r['subem']} "
            f"running_f1={running_f1:.1f}% running_em={running_em:.1f}% "
            f"running_subem={running_sub:.1f}% n_facts={r['n_facts']} "
            f"n_ret={r['n_retrieved']} dt={dt:.1f}s",
            flush=True,
        )

        if (qi + 1) % 5 == 0:
            save_results(per_q, n_total, partial=True)

    elapsed = time.time() - t_start
    save_results(per_q, n_total, partial=False)

    try:
        await g.close()
    except Exception:
        pass

    f1s = [r["f1"] for r in per_q]
    ems = [r["em"] for r in per_q]
    subems = [r["subem"] for r in per_q]
    print(f"\n{'='*60}", flush=True)
    print(f"  Graphiti × LME-KU (Opus) — n={len(per_q)}", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  F1:    {np.mean(f1s)*100:.2f}%", flush=True)
    print(f"  EM:    {np.mean(ems)*100:.2f}%", flush=True)
    print(f"  SubEM: {np.mean(subems)*100:.2f}%", flush=True)
    print(f"  time:  {elapsed:.1f}s", flush=True)
    print(f"  saved: {RESULT_FILE}", flush=True)


if __name__ == "__main__":
    asyncio.run(run())
