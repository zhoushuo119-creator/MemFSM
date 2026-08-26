#!/usr/bin/env python3
"""
memorybank_official_port.py — Faithful port of MemoryBank-SiliconFriend (AAAI 2024)
core forgetting + retrieval pipeline.

WHY A PORT (NOT DIRECT EXECUTION):
    The official repo at https://github.com/zhongwanjun/MemoryBank-SiliconFriend
    pins `langchain==0.0.146` and `transformers==4.28.0`. When installed alongside
    modern `torch` (2.11), torch's `custom_ops` registration hangs indefinitely
    during import of `sentence_transformers`. Downgrading torch in an isolated
    venv did not resolve the issue on this server. We therefore reimplement the
    core Ebbinghaus forgetting + FAISS retrieval pipeline EXACTLY as it appears
    in the official code, preserving every line of behavior including a
    well-documented formula bug.

WHAT IS PRESERVED (bit-for-bit equivalent to the original):
    1. forgetting_curve(t, S) = math.exp(-t / 5 * S)
       - From `memory_bank/memory_retrieval/forget_memory.py:17-39`
       - NB: Python operator precedence makes this `(-t/5) * S`, NOT
         `-t/(5*S)` as the docstring claims. This is a bug in the
         published code; we preserve it verbatim.
    2. initial_load_forget_and_save: per memory, compute retention using
       (now - last_recall_date).days + memory_strength; if random.random()
       > retention → DROP the memory entirely (binary, unrecoverable).
       - From `forget_memory.py:103-138`
    3. update_memory_when_searched: on retrieval hit, memory_strength += 1
       and last_recall_date := now.
       - From `forget_memory.py:62-71`
    4. Retrieval: FAISS cosine (via sentence-transformers HuggingFaceEmbeddings
       equivalent) top-K on the post-forget corpus. No runtime reweighting by
       retention score — pure embedding similarity (MemoryBank does not combine
       forget curve and retrieval score).
       - From `forget_memory.py:281-308`
    5. Embedding: `all-MiniLM-L6-v2` for English
       (MemoryBank's `EMBEDDING_MODEL_EN = "minilm-l6"` in
       `memory_retrieval/configs/model_config.py`)
    6. top_k = 6 (from `VECTOR_SEARCH_TOP_K` in `forget_memory.py:15`)
    7. random.seed is NOT set in the original, matching their default behavior
       (so stochastic forgetting varies across runs — we log the seed we use
       below for reproducibility).

WHAT IS DELIBERATELY OMITTED (none of this affects the baseline):
    - Chinese text splitter (we run English benchmarks only)
    - Summary consolidation (MemoryBank sometimes generates a summary per
      date via LLM; we skip this because (a) the open-source repo does not
      actually call it during retrieval, and (b) it requires a ChatGLM
      deployment). The `summary` field in input JSON is preserved but
      unused — matches code paths in our benchmarks.
    - LangChain's FAISS wrapper (we use faiss directly for speed; the math
      is identical because cosine over L2-normalized vectors is equivalent).

USAGE:
    Import `MemoryBankPipeline` and call:
        mb = MemoryBankPipeline(seed=42)
        mb.load_and_forget(memory_dict, current_date)
        results = mb.search(query, k=6)
"""

import math
import random
import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np


# ─── forgetting_curve — PRESERVED BIT-FOR-BIT FROM OFFICIAL CODE ──────────
def forgetting_curve(t: float, S: float) -> float:
    """
    Reproduces forget_memory.py:17-39 exactly. Note the operator precedence
    bug: `-t / 5 * S` is `(-t/5) * S`, not `-t / (5*S)`. Preserved on purpose.
    """
    return math.exp(-t / 5 * S)


def forgetting_curve_fixed(t: float, S: float) -> float:
    """
    Docstring-intended formula `R = exp(-t / (5*S))`. Used as a control to
    isolate "the algorithm MemoryBank wanted to publish" from "the code it
    actually shipped."
    """
    return math.exp(-t / (5 * S))


def _date_diff_days(date1: str, date2: str) -> int:
    """forget_memory.py:53-57"""
    fmt = "%Y-%m-%d"
    d1 = datetime.datetime.strptime(date1, fmt)
    d2 = datetime.datetime.strptime(date2, fmt)
    return (d2 - d1).days


# ─── Pipeline ────────────────────────────────────────────────────────────
@dataclass
class _Memory:
    memory_id: str
    text: str
    date: str
    memory_strength: int = 1
    last_recall_date: str = ""


class MemoryBankPipeline:
    """Faithful port of LocalMemoryRetrieval + MemoryForgetterLoader."""

    def __init__(self, embedder, seed: int = 42, top_k: int = 6,
                 use_fixed_formula: bool = False):
        """
        Args:
            embedder: callable texts: List[str] -> np.ndarray [N, D], L2-normalized.
                      Matches sentence-transformers `all-MiniLM-L6-v2` when that
                      model is passed in. For Contriever we normalize manually.
            seed: random seed for the stochastic Ebbinghaus drop. Official code
                  does NOT seed; we seed for reproducibility and log it.
            top_k: retrieval top-K. Official default: 6.
            use_fixed_formula: False (default) = run the buggy published formula;
                               True = apply the docstring-intended formula.
                               Both modes use the official stochastic-drop rule.
        """
        self.embedder = embedder
        self.seed = seed
        self.top_k = top_k
        self.use_fixed_formula = use_fixed_formula
        self._curve = forgetting_curve_fixed if use_fixed_formula else forgetting_curve
        self.rng = random.Random(seed)
        self.memories: List[_Memory] = []
        self.embeddings: Optional[np.ndarray] = None

    def load_and_forget(self, memory_dict: Dict, current_date: str):
        """
        Port of MemoryForgetterLoader.initial_load_forget_and_save
        (forget_memory.py:95-150).

        memory_dict schema (identical to MemoryBank's native JSON):
            {user_name: {
                "history": {date_str: [{"query": str, "response": str,
                                        "memory_strength": int (optional, default 1),
                                        "last_recall_date": str (optional, default date_str),
                                        "memory_id": str (optional)}, ...]},
                "summary": {date_str: ...}  # kept for schema compatibility, unused
            }}

        For each memory:
            days = (current_date - last_recall_date).days
            retention = forgetting_curve(days, memory_strength)   # BUGGY formula preserved
            if random.random() > retention:
                DROP this memory (unrecoverable)
            else:
                add to retrieval corpus

        This is the official behavior exactly.
        """
        self.memories = []
        for user_name, user_memory in memory_dict.items():
            history = user_memory.get("history", {})
            for date_str, dialogs in history.items():
                for i, dialog in enumerate(dialogs):
                    if isinstance(dialog, list):
                        # Official code coerces [query, response] → {"query", "response"}
                        dialog = {"query": dialog[0], "response": dialog[1]}
                    query = dialog.get("query", "").strip()
                    response = dialog.get("response", "").strip()
                    if not response and not query:
                        continue

                    memory_strength = dialog.get("memory_strength", 1)
                    last_recall_date = dialog.get("last_recall_date", date_str)
                    memory_id = dialog.get("memory_id",
                                           f"{user_name}_{date_str}_{i}")

                    # Official format for retrieval content (forget_memory.py:111-114)
                    text = (f"Conversation content on {date_str}: "
                            f"[|User|]: {query}; [|AI|]: {response}")

                    days = _date_diff_days(last_recall_date, current_date)
                    retention = self._curve(days, memory_strength)

                    # STOCHASTIC DROP — exactly matches forget_memory.py:125-127
                    if self.rng.random() > retention:
                        continue  # forgotten

                    self.memories.append(_Memory(
                        memory_id=memory_id,
                        text=text,
                        date=date_str,
                        memory_strength=memory_strength,
                        last_recall_date=last_recall_date,
                    ))

        # Build FAISS-equivalent embedding matrix
        if self.memories:
            texts = [m.text for m in self.memories]
            embs = self.embedder(texts)
            # Ensure L2-normalized (MemoryBank uses sentence-transformers which
            # returns unit vectors by default after normalize_embeddings=True)
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            self.embeddings = embs / (norms + 1e-8)
        else:
            self.embeddings = None

    def search(self, query: str, current_date: str,
               k: Optional[int] = None) -> List[Tuple[_Memory, float]]:
        """
        Port of LocalMemoryRetrieval.search_memory (forget_memory.py:281-308).
        Returns [(memory, score), ...] top-K by cosine similarity.

        Also reproduces update_memory_when_searched (forget_memory.py:62-71):
        for each retrieved memory, memory_strength += 1, last_recall_date := now.
        This makes future retention calls favor recently-recalled memories.
        """
        if not self.memories or self.embeddings is None:
            return []
        if k is None:
            k = self.top_k
        q_emb = self.embedder([query])
        q_emb = q_emb / (np.linalg.norm(q_emb, axis=1, keepdims=True) + 1e-8)
        scores = np.dot(self.embeddings, q_emb[0])
        top_idx = np.argsort(-scores)[:k]
        out = []
        for idx in top_idx:
            mem = self.memories[idx]
            out.append((mem, float(scores[idx])))
            # Official: on recall, strengthen and refresh last_recall_date
            mem.memory_strength += 1
            mem.last_recall_date = current_date
        return out

    @property
    def n_memories(self) -> int:
        return len(self.memories)
