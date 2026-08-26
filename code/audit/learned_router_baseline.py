#!/usr/bin/env python3
"""
learned_router_baseline.py — Train a simple learned visibility classifier on
hand-crafted (query, memory, lifecycle) features and compare against MemFSM
Config D (no router) and Config E (with router) on ValidMem v1.1.

Reviewer steel-man: "Could a small learned model with the same inputs MemFSM
has subsume the explicit FSM + handcrafted router?"

Protocol:
  1. Build (query, memory, label) examples from ValidMem 466 cases.
     Labels: ground_truth → 1; all decoys (superseded / expired / irrelevant)
     → 0; same-domain noise (added at eval) → 0. (`ground_truth` is already
     intent-aware, so the label is correct regardless of query intent.)
  2. Features per pair (10-dim):
        - cosine(query, memory)
        - cosine_rank within case
        - days_since_creation = current_day - memory.created_day
        - max-cosine to newer in-case memory (supersedure proxy)
        - max-cosine to older in-case memory
        - memory text length (chars / 100)
        - query length
        - query has historical markers (regex: used to / did I / previously /
          before / past / former)
        - query has temporal markers (regex: now / currently / today / latest
          / current)
        - has explicit expiry markers in memory (until / expires / valid)
  3. 5-fold CV stratified by part (A/B/C). LogisticRegression and MLP.
  4. End-to-end accuracy: on each held-out fold, score every candidate (gt +
     decoys + same-domain distractors), keep predicted-visibility=1, feed
     through GPT-4o-mini answer LLM, score with the existing 3-judge majority.
  5. Compare Learned Router vs MemFSM Config D / Config E on Part A/B/C.

Output:
  local_run/learned_router/results.json
  local_run/learned_router/per_case.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json
import os
import re
import sys
import time
import threading
import requests
import concurrent.futures as cf
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold

REPO = Path(f"{_REPO}")
OUT_DIR = REPO / "local_run/learned_router"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LLM_KEY = os.environ.get("LLM_API_KEY",
    "").strip()
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
LLM_BASE = os.environ.get("LLM_BASE_URL",
    "https://api.openai.com/v1")

# ─── Embedder (offline) ────────────────────────────────────────────────────
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
from sentence_transformers import SentenceTransformer
print("[loader] Contriever ...", flush=True)
encoder = SentenceTransformer("facebook/contriever-msmarco")
print("[loader] OK", flush=True)


def embed(texts):
    e = encoder.encode(texts, show_progress_bar=False, batch_size=64)
    n = np.linalg.norm(e, axis=1, keepdims=True)
    return e / (n + 1e-8)


# ─── Regex helpers ──────────────────────────────────────────────────────────
_HIST = re.compile(r"\b(used to|did I|previously|before|past|former|earlier|history|历史|过去|曾经|以前)\b", re.I)
_CURR = re.compile(r"\b(now|currently|today|latest|current|目前|当前|现在|最新)\b", re.I)
_EXPIRY = re.compile(r"\b(until|expires|valid|deadline|ends|有效|截止|过期|到期)\b", re.I)


def has_hist(t): return 1 if _HIST.search(t) else 0
def has_curr(t): return 1 if _CURR.search(t) else 0
def has_expiry(t): return 1 if _EXPIRY.search(t) else 0


# ─── Build (case, candidate, label, features) ──────────────────────────────
def main():
    print("[main] loading dataset ...", flush=True)
    mb = json.load(open(REPO / "data/validmem/validmem.json"))
    cases = mb["cases"]
    mems_by_id = {m["mem_id"]: m for m in mb["memories"]}

    # Embed all memories + queries once
    all_mem_ids = list(mems_by_id.keys())
    print(f"[embed] {len(all_mem_ids)} memories ...", flush=True)
    mem_texts = [mems_by_id[mid]["description"] for mid in all_mem_ids]
    mem_embs = embed(mem_texts)
    mem_emb_by_id = {mid: mem_embs[i] for i, mid in enumerate(all_mem_ids)}

    print(f"[embed] {len(cases)} queries ...", flush=True)
    case_qe = embed([c["query"] for c in cases])
    case_qe_by_id = {c["id"]: case_qe[i] for i, c in enumerate(cases)}

    # Build training examples per case
    print("[build] feature matrix ...", flush=True)
    rows = []  # (case_id, mem_id, label, feature_vec, part)
    case_candidates = {}  # case_id → list of candidate mem_ids

    for c in cases:
        cid = c["id"]
        gt = set(c.get("ground_truth", []))
        sup = set(c.get("superseded_decoys", []))
        exp_ = set(c.get("expired_decoys", []))
        irr = set(c.get("irrelevant_decoys", []))
        all_cand = list(gt | sup | exp_ | irr)
        # Add 10 same-domain distractors
        domain = c.get("domain", "")
        already = set(all_cand)
        same_domain = [mid for mid in all_mem_ids
                        if mid not in already
                        and mems_by_id[mid].get("domain") == domain]
        all_cand.extend(same_domain[:10])

        if not all_cand:
            continue
        case_candidates[cid] = all_cand

        q = c["query"]
        cur_day = c.get("current_day", 0)
        qe = case_qe_by_id[cid]
        cand_embs = np.array([mem_emb_by_id[mid] for mid in all_cand])
        cosines = cand_embs @ qe  # shape (n_cand,)
        ranks = np.argsort(-cosines).argsort()  # 0=top
        # Within-case mem-mem cosine matrix
        mm_cos = cand_embs @ cand_embs.T

        for i, mid in enumerate(all_cand):
            m = mems_by_id[mid]
            label = 1 if mid in gt else 0
            # Features
            ttext = m["description"]
            cd = m.get("created_day", 0)
            # Newer in-case = candidates whose memory has later created_day
            newer_idxs = [j for j, mid2 in enumerate(all_cand)
                          if mems_by_id[mid2].get("created_day", 0) > cd
                          and mid2 != mid]
            older_idxs = [j for j, mid2 in enumerate(all_cand)
                          if mems_by_id[mid2].get("created_day", 0) < cd
                          and mid2 != mid]
            max_newer = float(mm_cos[i, newer_idxs].max()) if newer_idxs else 0.0
            max_older = float(mm_cos[i, older_idxs].max()) if older_idxs else 0.0

            feat = [
                float(cosines[i]),
                int(ranks[i]),
                cur_day - cd,
                max_newer,
                max_older,
                len(ttext) / 100.0,
                len(q) / 100.0,
                has_hist(q),
                has_curr(q),
                has_expiry(ttext),
            ]
            rows.append((cid, mid, label, feat, c["part"]))

    feats = np.array([r[3] for r in rows])
    labels = np.array([r[2] for r in rows])
    case_ids = [r[0] for r in rows]
    parts = [r[4] for r in rows]
    print(f"[build] {len(rows)} examples ({sum(labels)} positive, {len(rows)-sum(labels)} negative)", flush=True)
    print(f"        feat shape: {feats.shape}", flush=True)

    # ─── 5-fold CV on cases (not pairs!) ────────────────────────────────────
    unique_cases = list({r[0] for r in rows})
    case_part = {c["id"]: c["part"] for c in cases}
    case_part_arr = [case_part[cid] for cid in unique_cases]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    case_to_pred = {}     # (cid, mid) → predicted_visibility (0/1)
    case_to_score = {}    # (cid, mid) → predicted_score (continuous)
    fold_metrics = []

    for fold_idx, (train_idx, test_idx) in enumerate(skf.split(unique_cases, case_part_arr)):
        train_cases = {unique_cases[i] for i in train_idx}
        test_cases = {unique_cases[i] for i in test_idx}
        # Map row indices
        train_mask = np.array([r[0] in train_cases for r in rows])
        test_mask = np.array([r[0] in test_cases for r in rows])

        clf_lr = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
        clf_lr.fit(feats[train_mask], labels[train_mask])
        pred_lr = clf_lr.predict(feats[test_mask])
        score_lr = clf_lr.predict_proba(feats[test_mask])[:, 1]

        clf_mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=500,
                                random_state=42, early_stopping=True)
        clf_mlp.fit(feats[train_mask], labels[train_mask])
        pred_mlp = clf_mlp.predict(feats[test_mask])

        # Use MLP for the final routing decision (slightly better non-linear)
        for i, mask_i in enumerate(np.where(test_mask)[0]):
            cid, mid = rows[mask_i][0], rows[mask_i][1]
            case_to_pred[(cid, mid)] = int(pred_mlp[i])
            case_to_score[(cid, mid)] = float(score_lr[i])

        # Pair-level metrics on this fold
        from sklearn.metrics import precision_recall_fscore_support, accuracy_score
        true = labels[test_mask]
        p_lr, r_lr, f_lr, _ = precision_recall_fscore_support(true, pred_lr, average="binary", zero_division=0)
        p_mlp, r_mlp, f_mlp, _ = precision_recall_fscore_support(true, pred_mlp, average="binary", zero_division=0)
        fold_metrics.append({
            "fold": fold_idx,
            "n_train_cases": len(train_cases),
            "n_test_cases": len(test_cases),
            "n_test_pairs": int(test_mask.sum()),
            "n_pos": int(true.sum()),
            "lr": {"precision": p_lr, "recall": r_lr, "f1": f_lr,
                   "acc": accuracy_score(true, pred_lr)},
            "mlp": {"precision": p_mlp, "recall": r_mlp, "f1": f_mlp,
                    "acc": accuracy_score(true, pred_mlp)},
        })
        print(f"[fold {fold_idx}] LR f1={f_lr:.3f} | MLP f1={f_mlp:.3f}", flush=True)

    # Aggregate
    print("\n[summary] pair-level metrics across 5 folds:")
    for m in fold_metrics:
        print(f"  fold {m['fold']}: LR f1={m['lr']['f1']:.3f} acc={m['lr']['acc']:.3f} | "
              f"MLP f1={m['mlp']['f1']:.3f} acc={m['mlp']['acc']:.3f}")

    # ─── Save retrieval predictions for downstream eval ─────────────────────
    out = {
        "n_cases": len(cases),
        "n_pairs": len(rows),
        "n_positive": int(sum(labels)),
        "feature_names": [
            "cosine_q_m", "rank", "days_since_creation",
            "max_cosine_to_newer_in_case", "max_cosine_to_older_in_case",
            "memory_len_per_100c", "query_len_per_100c",
            "query_has_hist_markers", "query_has_curr_markers",
            "memory_has_expiry_markers",
        ],
        "fold_pair_metrics": fold_metrics,
        "case_predictions": [
            {
                "case_id": cid,
                "candidate_predictions": [
                    {"mem_id": mid,
                     "predicted_visible": case_to_pred.get((cid, mid), 0),
                     "score": case_to_score.get((cid, mid), 0.0),
                     "is_ground_truth": mid in set(c.get("ground_truth", []))}
                    for mid in case_candidates.get(cid, [])
                ],
            }
            for cid, c in zip([cs["id"] for cs in cases], cases)
        ],
    }
    json.dump(out, open(OUT_DIR / "predictions.json", "w"), ensure_ascii=False, indent=2)
    print(f"\n[saved] {OUT_DIR/'predictions.json'}")
    print(f"[next] downstream answer-LLM eval will read this and compare to MemFSM Config D/E")


if __name__ == "__main__":
    main()
