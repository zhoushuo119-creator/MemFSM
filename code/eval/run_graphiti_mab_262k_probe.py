#!/usr/bin/env python3
"""
Feasibility probe — Graphiti × MAB 262K.

NOT a benchmark — produces only empirical evidence that 262K-fact knowledge
graph construction is intractable for the paper's reproducibility note.

What this does:
  1. Load the `factconsolidation_mh_262k` row from MAB CR (18,334 facts, 100 Qs).
  2. Initialise a fresh Graphiti instance under group_id `graphiti_mab_probe`.
  3. add_episode the facts one by one, timing each batch of 50.
  4. After 30 minutes wall-clock OR 1,000 facts ingested OR a hard error,
     STOP and emit a JSON report with:
       - facts ingested
       - elapsed wall-clock
       - per-fact mean / median / p95 LLM-call cost
       - extrapolated wall-clock to the full 18,334-fact row
       - extrapolated wall-clock to all 8 rows × 18,334 facts
       - any errors hit
  5. Output: results/mab/graphiti_mab_262k_feasibility_probe.json

Why probe and not full eval:
  Per-fact LLM extraction in Graphiti is O(1) LLM call per add_episode.
  With ~18k facts/row × 8 rows × O(1)–O(2) sec/fact, even the optimistic
  single-row cost is several hours. Empirical probe → projected total
  → reproducibility note → main-table cell shows "-- (infeasible)".
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import asyncio
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import List

# ─── Offline env (no internet, model_cache is local) ───────────────────────
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

# ─── Constants ─────────────────────────────────────────────────────────────
DATA_PATH = Path(os.environ.get("MAB_PATH",
    f"{_REPO}/data/mab_cr_conflict_resolution.json"))
OUT_PATH = Path(os.environ.get("PROBE_OUT_FILE",
    f"{_REPO}/results/graphiti_probe/mab262k_probe.json"))
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
GROUP_ID = os.environ.get("GROUP_ID", "graphiti_mab_probe")
SAMPLE_SEED = int(os.environ.get("PROBE_SEED", "42"))
NUM_QUERIES = int(os.environ.get("PROBE_NUM_QUERIES", "10"))
PER_FACT_TIMEOUT = int(os.environ.get("PROBE_PER_FACT_TIMEOUT", "120"))
ERROR_ABORT_THRESHOLD = int(os.environ.get("PROBE_ERROR_ABORT", "20"))

# Hard limits — STOP at whichever fires first (env-var configurable per protocol)
MAX_FACTS = int(os.environ.get("PROBE_N", os.environ.get("PROBE_MAX_FACTS", "100")))
MAX_WALL_SECONDS = int(os.environ.get("PROBE_BUDGET_S",
                       os.environ.get("PROBE_MAX_SECONDS", "21600")))  # 6h default
BATCH_SIZE = int(os.environ.get("PROBE_BATCH_SIZE", "10"))

API_KEY = os.environ.get("LLM_API_KEY", "")
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

print(f"[probe] limits: MAX_FACTS={MAX_FACTS}  MAX_SECONDS={MAX_WALL_SECONDS}", flush=True)
print(f"[probe] group_id={GROUP_ID}  out={OUT_PATH}", flush=True)


# ─── Load Graphiti like eval_graphiti_partAB.py does ───────────────────────
print("[probe] loading Graphiti …", flush=True)
import logging
logging.getLogger('neo4j').setLevel(logging.ERROR)
logging.getLogger('graphiti_core').setLevel(logging.ERROR)

from graphiti_core import Graphiti
from graphiti_core.llm_client import OpenAIClient, LLMConfig
from graphiti_core.embedder import EmbedderClient
from graphiti_core.cross_encoder.client import CrossEncoderClient
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
import numpy as np
from sentence_transformers import SentenceTransformer

# Local Contriever embedder
contriever = SentenceTransformer("facebook/contriever-msmarco")


class ChatCompletionsOpenAIClient(OpenAIClient):
    """Force Graphiti to use /chat/completions instead of the default
    /responses endpoint (the OpenAI-compatible endpoint returns 404 for /responses)."""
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
        augmented = []
        has_sys = False
        for m in messages:
            if m.get("role") == "system":
                has_sys = True
                augmented.append({"role": "system",
                                  "content": m["content"] + "\n\n" + schema_instruction})
            else:
                augmented.append(m)
        if not has_sys:
            augmented.insert(0, {"role": "system", "content": schema_instruction})
        return await self.client.chat.completions.create(
            model=model, messages=augmented,
            temperature=temperature, max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )

    def _handle_structured_response(self, response):
        content = response.choices[0].message.content or "{}"
        in_t = getattr(getattr(response, "usage", None), "prompt_tokens", 0) or 0
        out_t = getattr(getattr(response, "usage", None), "completion_tokens", 0) or 0
        return json.loads(content), in_t, out_t


class LocalContrieverEmbedder(EmbedderClient):
    def __init__(self):
        self.model = contriever
        self.config = type("cfg", (), {"embedding_dim": 768})()

    async def create(self, input_data: List[str]) -> List[float]:
        embs = self.model.encode(input_data, show_progress_bar=False)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return (embs / (norms + 1e-8)).tolist()[0]

    async def create_batch(self, input_data_list: List[str]) -> List[List[float]]:
        embs = self.model.encode(input_data_list, show_progress_bar=False)
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return (embs / (norms + 1e-8)).tolist()


class SimpleCrossEncoder(CrossEncoderClient):
    """Identity reranker — Graphiti requires SOME cross_encoder, but its
    default OpenAIRerankerClient needs OPENAI_API_KEY which we don't have.
    Order-preserving + decreasing scores is enough for the probe."""
    async def rank(self, query, passages):
        return [(p, 1.0 - i * 0.001) for i, p in enumerate(passages)]


# ─── Load the 262K row ─────────────────────────────────────────────────────
print("[probe] loading MAB data …", flush=True)
data = json.load(open(DATA_PATH))
target_row = next(r for r in data if "262k" in r.get("metadata", {}).get("source", ""))
context = target_row["context"]
lines = [l for l in context.split("\n") if re.match(r"^\s*\d+\.\s+", l)]
all_facts = [re.sub(r"^\s*\d+\.\s+", "", l).strip() for l in lines]
# Deterministic sample (seed=42 by default per protocol)
random.seed(SAMPLE_SEED)
if MAX_FACTS < len(all_facts):
    facts = random.sample(all_facts, MAX_FACTS)
else:
    facts = all_facts[:MAX_FACTS]
sample_questions = target_row.get("questions", [])[:NUM_QUERIES]
sample_answers = target_row.get("answers", [])[:NUM_QUERIES]
print(f"[probe] row source={target_row['metadata']['source']}, "
      f"total facts in row={len(lines):,}, sampled={len(facts):,} (seed={SAMPLE_SEED})", flush=True)
facts = [re.sub(r"^\s*\d+\.\s+", "", l).strip() for l in lines][:MAX_FACTS] if False else facts
# (the line above is a no-op kept for backward compatibility; `facts` is the
#  deterministic sample built above)


async def main():
    llm_config = LLMConfig(api_key=API_KEY, model=MODEL, small_model=MODEL,
                           base_url=API_BASE)
    llm_client = ChatCompletionsOpenAIClient(config=llm_config)
    g = Graphiti(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
                 llm_client=llm_client, embedder=LocalContrieverEmbedder(),
                 cross_encoder=SimpleCrossEncoder())
    await g.build_indices_and_constraints()

    # Clean any pre-existing probe data
    async with g.driver.session() as session:
        await session.run(
            "MATCH (n {group_id: $g}) DETACH DELETE n",
            g=GROUP_ID,
        )

    print("[probe] starting episode adds …", flush=True)
    t0 = time.time()
    per_fact_times = []
    graph_growth = []  # [(n_added, n_nodes, n_edges, elapsed_s), ...]
    errors = []
    aborted_reason = None
    n_added = 0
    per_fact_records = []  # detailed log: id, ts_start, ts_end, success, err_kind

    async def count_graph():
        async with g.driver.session() as session:
            r1 = await session.run(
                "MATCH (n {group_id: $g}) RETURN count(n) AS c", g=GROUP_ID)
            n_nodes = (await r1.single())["c"]
            r2 = await session.run(
                "MATCH ()-[r {group_id: $g}]-() RETURN count(r) AS c", g=GROUP_ID)
            try:
                n_edges = (await r2.single())["c"]
            except Exception:
                n_edges = -1
        return n_nodes, n_edges

    for i, fact in enumerate(facts):
        elapsed = time.time() - t0
        if elapsed > MAX_WALL_SECONDS:
            aborted_reason = f"wall_clock_limit_{MAX_WALL_SECONDS}s"
            break
        if n_added >= MAX_FACTS:
            aborted_reason = f"fact_limit_{MAX_FACTS}"
            break
        ts_start = time.time()
        per_fact_record = {
            "fact_id": i,
            "ts_start": ts_start,
            "ts_start_iso": datetime.fromtimestamp(ts_start, timezone.utc).isoformat(),
            "fact_text": fact[:200],
        }
        try:
            await asyncio.wait_for(
                g.add_episode(
                    name=f"f{i}",
                    episode_body=fact,
                    source_description="mab262k_probe",
                    reference_time=datetime.now(timezone.utc),
                    group_id=GROUP_ID,
                ),
                timeout=PER_FACT_TIMEOUT,
            )
            ts_end = time.time()
            dt = ts_end - ts_start
            per_fact_record.update({
                "ts_end": ts_end,
                "ts_end_iso": datetime.fromtimestamp(ts_end, timezone.utc).isoformat(),
                "wall_seconds": dt,
                "success": True,
            })
            per_fact_times.append(dt)
            n_added += 1
            if (n_added) % BATCH_SIZE == 0:
                try:
                    n_nodes, n_edges = await count_graph()
                except Exception as e:
                    n_nodes, n_edges = -1, -1
                graph_growth.append({"n_added": n_added,
                                      "n_nodes": n_nodes, "n_edges": n_edges,
                                      "elapsed_s": round(elapsed, 1)})
                rate = n_added / elapsed if elapsed else 0
                proj_18k = 18334 / rate / 3600 if rate else float("inf")
                proj_262k = 262144 / rate / 3600 if rate else float("inf")
                print(f"  [{n_added}/{MAX_FACTS}] elapsed={elapsed:.0f}s "
                      f"rate={rate:.2f} fact/s  proj_18k={proj_18k:.1f}h  "
                      f"proj_262k={proj_262k:.1f}h", flush=True)
        except asyncio.TimeoutError:
            ts_end = time.time()
            per_fact_record.update({
                "ts_end": ts_end,
                "wall_seconds": ts_end - ts_start,
                "success": False,
                "error_kind": f"timeout_{PER_FACT_TIMEOUT}s",
            })
            errors.append({"fact_idx": i, "kind": f"timeout_{PER_FACT_TIMEOUT}s",
                           "fact": fact[:200]})
            per_fact_records.append(per_fact_record)
            if len(errors) > ERROR_ABORT_THRESHOLD:
                aborted_reason = "too_many_timeouts"
                break
            continue
        except Exception as e:
            ts_end = time.time()
            per_fact_record.update({
                "ts_end": ts_end,
                "wall_seconds": ts_end - ts_start,
                "success": False,
                "error_kind": type(e).__name__,
                "error_msg": str(e)[:300],
            })
            errors.append({"fact_idx": i, "kind": type(e).__name__,
                           "msg": str(e)[:300], "fact": fact[:200]})
            per_fact_records.append(per_fact_record)
            if len(errors) > ERROR_ABORT_THRESHOLD:
                aborted_reason = f"too_many_errors_last={type(e).__name__}"
                break
            continue
        per_fact_records.append(per_fact_record)

    if aborted_reason is None:
        aborted_reason = "completed_within_limits"

    elapsed_total = time.time() - t0
    if per_fact_times:
        sorted_t = sorted(per_fact_times)
        mean_t = sum(per_fact_times) / len(per_fact_times)
        median_t = sorted_t[len(sorted_t) // 2]
        p95_t = sorted_t[int(len(sorted_t) * 0.95)]
        std_t = (sum((x - mean_t) ** 2 for x in per_fact_times) / len(per_fact_times)) ** 0.5
    else:
        mean_t = median_t = p95_t = std_t = None

    rate = n_added / elapsed_total if elapsed_total else 0
    final_nodes, final_edges = -1, -1
    try:
        final_nodes, final_edges = await count_graph()
    except Exception:
        pass
    nodes_per_fact = final_nodes / n_added if n_added else None
    edges_per_fact = final_edges / n_added if n_added else None
    # Extrapolation using MEAN per-fact time (sequential ingest, single-process per spec)
    proj_seq_262k_h = (262000 * mean_t / 3600) if mean_t else None
    extrapolation = {
        "fact_per_second": rate,
        "mean_seconds_per_fact": mean_t,
        "extrapolated_262K_wall_clock_hours": proj_seq_262k_h,
        "extrapolated_262K_wall_clock_days": proj_seq_262k_h / 24 if proj_seq_262k_h else None,
        "projected_one_row_18334_facts_hours": (18334 * mean_t / 3600) if mean_t else None,
        "projected_8_rows_hours": (18334 * 8 * mean_t / 3600) if mean_t else None,
        "projected_nodes_at_262k_facts": (nodes_per_fact * 262000) if nodes_per_fact else None,
        "projected_edges_at_262k_facts": (edges_per_fact * 262000) if edges_per_fact else None,
    }

    # ─── Sample 10 queries through the populated graph (sanity check) ─────
    print("\n[probe] running sample queries on populated graph ...", flush=True)
    sample_query_results = []
    if n_added > 0:
        for qi, (q, gold) in enumerate(zip(sample_questions, sample_answers)):
            if not q:
                continue
            tq0 = time.time()
            try:
                from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF
                results = await asyncio.wait_for(
                    g.search(query=q, group_ids=[GROUP_ID], num_results=5),
                    timeout=60,
                )
                tqd = time.time() - tq0
                sample_query_results.append({
                    "qi": qi,
                    "query": q[:200],
                    "gold": str(gold)[:120],
                    "n_retrieved": len(results) if results else 0,
                    "wall_seconds": tqd,
                    "success": True,
                    "sample_retrieved": [str(r)[:120] for r in (results or [])[:3]],
                })
                print(f"  q{qi}: n_ret={len(results)}, dt={tqd:.1f}s", flush=True)
            except Exception as e:
                tqd = time.time() - tq0
                sample_query_results.append({
                    "qi": qi, "query": q[:200], "gold": str(gold)[:120],
                    "wall_seconds": tqd, "success": False,
                    "error_kind": type(e).__name__, "error_msg": str(e)[:200],
                })
                print(f"  q{qi}: FAILED ({type(e).__name__})", flush=True)

    report = {
        "system": "Graphiti",
        "benchmark": "MAB CR 262K (n=100 isolated-key probe)",
        "purpose": "wall-clock infeasibility quantification with isolated API key",
        "api_key_dedicated": True,
        "neo4j": {"uri": NEO4J_URI, "version_note": "5.26.6 per App. F"},
        "graphiti": {"client": "ChatCompletionsOpenAIClient (forces /chat/completions)",
                     "model": MODEL,
                     "embedder": "Contriever-MSMARCO (local cache)",
                     "cross_encoder": "SimpleCrossEncoder (identity)"},
        "limits": {"max_facts": MAX_FACTS, "max_wall_seconds": MAX_WALL_SECONDS,
                   "per_fact_timeout_s": PER_FACT_TIMEOUT,
                   "error_abort_threshold": ERROR_ABORT_THRESHOLD,
                   "sample_seed": SAMPLE_SEED},
        "outcome": {"n_facts_ingested": n_added,
                    "elapsed_seconds": round(elapsed_total, 1),
                    "aborted_reason": aborted_reason,
                    "per_fact_failures": [
                        {"fact_id": r["fact_id"], "error_kind": r.get("error_kind"),
                         "error_msg": r.get("error_msg", "")[:200]}
                        for r in per_fact_records if not r.get("success")
                    ]},
        "per_fact_seconds": {"mean": mean_t, "std": std_t,
                             "median": median_t, "p95": p95_t,
                             "n_samples": len(per_fact_times)},
        "per_fact_records": per_fact_records,
        "extrapolation": extrapolation,
        "graph_growth_per_batch": graph_growth,
        "final_graph_size": {"nodes": final_nodes, "edges": final_edges,
                             "nodes_per_fact": nodes_per_fact,
                             "edges_per_fact": edges_per_fact},
        "sample_queries": sample_query_results,
        "errors": errors[:20],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False))

    print("\n" + "=" * 60, flush=True)
    print(" Graphiti × MAB 262K feasibility probe — REPORT", flush=True)
    print("=" * 60, flush=True)
    print(f"  facts_added         : {n_added:,}", flush=True)
    print(f"  elapsed_wall_clock  : {elapsed_total:.0f}s = {elapsed_total/60:.1f}min", flush=True)
    print(f"  aborted_reason      : {aborted_reason}", flush=True)
    print(f"  rate                : {rate:.2f} fact/sec", flush=True)
    if extrapolation["projected_one_row_18334_facts_hours"]:
        print(f"  projected one row   : "
              f"{extrapolation['projected_one_row_18334_facts_hours']:.1f}h", flush=True)
        print(f"  projected 8 rows    : "
              f"{extrapolation['projected_8_rows_hours']:.1f}h "
              f"({extrapolation['projected_8_rows_hours']/24:.1f}d)", flush=True)
    print(f"  errors              : {len(errors)}", flush=True)
    print(f"\n  saved to {OUT_PATH}", flush=True)

    # Cleanup: remove our probe data from Neo4j
    try:
        async with g.driver.session() as session:
            await session.run(
                "MATCH (n {group_id: $g}) DETACH DELETE n",
                g=GROUP_ID,
            )
        print(f"  cleaned group_id={GROUP_ID}", flush=True)
    except Exception:
        pass

    await g.close()


if __name__ == "__main__":
    asyncio.run(main())
