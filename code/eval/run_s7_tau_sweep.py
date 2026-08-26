#!/usr/bin/env python3
"""
run_s7_tau_sweep.py — extended τ threshold sweep on ValidMem v1.1 (n=466).

Sweeps the conflict-detection cosine threshold τ ∈ {0.60, 0.65, 0.70, 0.75,
0.80, 0.90} and re-evaluates Config D (full MemFSM: superseded filter +
expired filter) on ValidMem v1.1.

Implementation
--------------
- Imports the canonical eval module `eval_validmem` (same module the rest
  of the codebase uses; cf. eval_validmem_threshold_ablation.py,
  eval_graphiti_partAB.py, run_hard30.py, etc.).
- Reuses its judge cache + LLM-conflict cache so the only thing that
  re-executes per τ is `detect_conflicts_at(threshold=τ)` plus any *new*
  cosine-candidate pairs that the lower thresholds bring in.
- Uses the project's standard 4o-mini-class endpoint (gpt-4o-mini) — same as
  the underlying eval_validmem module.
- Per-τ results are written one-per-file to
    results/validmem/s7_tau_sweep/tau_<τ>.json
  plus a combined summary at .../summary.json.

Each τ pass is dominated by judge-cache hits after the first τ, so wall time is
~30–60 min/τ rather than ~3 h/τ.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import sys
import time
import random
from pathlib import Path
from collections import defaultdict

import numpy as np

# ─── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
REPO_DIR = SCRIPT_DIR.parent.parent
DATA_FILE = Path(os.environ.get(
    "VALIDMEM_PATH",
    f"{_REPO}/data/validmem/validmem.json"))
OUT_DIR = REPO_DIR / "results" / "validmem" / "s7_tau_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Pull in canonical eval module ──────────────────────────────────────────
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, f"{_REPO}/code/eval")
import eval_validmem as em  # noqa: E402

# Pre-load Contriever from local cache to avoid HF Hub fetch (no internet)
from sentence_transformers import SentenceTransformer  # noqa: E402
em._encoder = SentenceTransformer("facebook/contriever-msmarco")

# Force the standard fast 4o-mini endpoint (and re-init its OpenAI client) so
# this ablation matches the rest of the project. Allow env override.
os.environ.setdefault("LLM_API_KEY", os.environ.get("LLM_API_KEY", ""))
em.EVAL_API_KEY = os.environ.get("LLM_API_KEY", em.EVAL_API_KEY)
em.EVAL_BASE_URL = os.environ.get("LLM_BASE_URL", em.EVAL_BASE_URL)
em.EVAL_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
from openai import OpenAI  # noqa: E402
em.llm = OpenAI(api_key=em.EVAL_API_KEY, base_url=em.EVAL_BASE_URL)

# ─── Sweep config ───────────────────────────────────────────────────────────
THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.90]
TOP_K = em.TOP_K
IRRELEVANT_NOISE_K = em.IRRELEVANT_NOISE_K
SEED = 42

# Override the constant the eval module exposes (some helpers default to it)
random.seed(SEED)
np.random.seed(SEED)


# ─── Per-τ Config-D evaluation ──────────────────────────────────────────────


def detect_conflicts_at(mems, embs, cache_file, threshold):
    """Reimplementation of em.detect_conflicts but with explicit threshold,
    so we can sweep without mutating module-level state. Mirrors the function
    in eval_validmem_threshold_ablation.py, returning (superseded, n_cand).
    """
    from collections import defaultdict as _dd
    superseded = set()
    if len(mems) < 2:
        return superseded, 0
    entities = []
    for m in mems:
        ce = m.get("conflict_entity")
        entities.append(str(ce).lower().strip() if ce else em.extract_entity_regex(m["description"]))
    groups = _dd(list)
    for i, e in enumerate(entities):
        groups[e].append(i)
    candidates = []
    for _e, idxs in groups.items():
        if len(idxs) < 2:
            continue
        subE = embs[idxs]
        sim = np.dot(subE, subE.T)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if sim[a][b] > threshold and mems[idxs[a]]["description"] != mems[idxs[b]]["description"]:
                    candidates.append((idxs[a], idxs[b]))
    cache = em.load_cache(cache_file)
    for i, j in candidates:
        if em.llm_check_contradiction(mems[i]["description"], mems[j]["description"], cache):
            older = i if int(mems[i].get("created_day", 0)) < int(mems[j].get("created_day", 0)) else j
            superseded.add(older)
    em.save_cache(cache, cache_file)
    return superseded, len(candidates)


def run_one_threshold(threshold, cases, memories_by_id, all_mem_ids):
    print(f"\n===== τ = {threshold} =====", flush=True)
    rng = random.Random(SEED)  # deterministic per-τ noise sampling

    totals = {
        "A": {"n": 0, "correct_D": 0, "gt_no_sup_D": 0},
        "B": {"n": 0, "correct_D": 0, "gt_no_exp_D": 0},
        "C": {"n": 0, "correct_D": 0},
        "ALL": {"n": 0, "correct_D": 0},
    }
    per_case = []
    tot_candidates = 0
    tot_superseded = 0

    t0 = time.time()
    for ci, case in enumerate(cases):
        part = case["part"]
        cd = int(case["current_day"])
        query = case["query"]
        expected = case["expected_answer"]
        gt = set(case.get("ground_truth", []))
        sup_dc = set(case.get("superseded_decoys", []))
        exp_dc = set(case.get("expired_decoys", []))
        irr_dc = set(case.get("irrelevant_decoys", []))

        pool = set(gt | sup_dc | exp_dc | irr_dc)
        others = [m for m in all_mem_ids if m not in pool]
        rng.shuffle(others)
        pool |= set(others[:IRRELEVANT_NOISE_K])

        mems, mem_ids = [], []
        for mid in pool:
            if mid in memories_by_id:
                mems.append(memories_by_id[mid])
                mem_ids.append(mid)
        if not mems:
            continue

        descs = [m["description"] for m in mems]
        embs = em.encode(descs)
        q_emb = em.encode([query])[0]

        superseded_local, n_cand = detect_conflicts_at(
            mems, embs, em.SHARED_CACHE, threshold)
        tot_candidates += n_cand
        tot_superseded += len(superseded_local)

        # Config D: superseded + expired filter
        idxs = em.retrieve(mems, embs, q_emb, cd, "D", superseded_local)
        retrieved = [mem_ids[i] for i in idxs]
        ans = em.generate_answer([descs[i] for i in idxs], query)
        ok, kw = em.judge_correct(ans, expected, case.get("wrong_answers", []), case)

        per_case.append({"id": case["id"], "part": part, "correct": ok, "keyword": kw,
                         "retrieved": retrieved, "n_superseded": len(superseded_local)})

        totals[part]["correct_D"] += int(ok)
        totals["ALL"]["correct_D"] += int(ok)
        if part == "A" and ok and all(rid not in sup_dc for rid in retrieved):
            totals["A"]["gt_no_sup_D"] += 1
        if part == "B" and ok and all(rid not in exp_dc for rid in retrieved):
            totals["B"]["gt_no_exp_D"] += 1
        totals[part]["n"] += 1
        totals["ALL"]["n"] += 1

        if (ci + 1) % 20 == 0:
            elapsed = time.time() - t0
            rate = (ci + 1) / max(elapsed, 1e-6)
            eta = (len(cases) - (ci + 1)) / max(rate, 1e-6)
            print(
                f"  [{ci+1}/{len(cases)}] D={totals['ALL']['correct_D']} "
                f"cand={tot_candidates} sup={tot_superseded} "
                f"ETA={eta/60:.0f}min",
                flush=True,
            )
            em.save_judge_cache()

    em.save_judge_cache()

    def pct(c, n):
        return round(100.0 * c / n, 2) if n else 0.0

    return {
        "threshold": threshold,
        "n_cases": totals["ALL"]["n"],
        "total_candidates_all_cases": tot_candidates,
        "total_superseded_all_cases": tot_superseded,
        "per_part": {
            p: {
                "n": totals[p]["n"],
                "D_correct": totals[p]["correct_D"],
                "D_pct": pct(totals[p]["correct_D"], totals[p]["n"]),
            }
            for p in "ABC"
        },
        "overall": {
            "correct": totals["ALL"]["correct_D"],
            "pct": pct(totals["ALL"]["correct_D"], totals["ALL"]["n"]),
        },
        "CRR_partA": {
            "correct": totals["A"]["gt_no_sup_D"],
            "pct": pct(totals["A"]["gt_no_sup_D"], totals["A"]["n"]),
        },
        "EAR_partB": {
            "correct": totals["B"]["gt_no_exp_D"],
            "pct": pct(totals["B"]["gt_no_exp_D"], totals["B"]["n"]),
        },
        "per_case": per_case,
    }


# ─── Driver ─────────────────────────────────────────────────────────────────


def main():
    print(f"Loading ValidMem from {DATA_FILE}", flush=True)
    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    all_mem_ids = list(memories_by_id.keys())
    print(f"  {len(memories_by_id)} memories, {len(cases)} cases  (version={data.get('version','?')})",
          flush=True)
    print(f"  thresholds = {THRESHOLDS}", flush=True)
    print(f"  out dir    = {OUT_DIR}", flush=True)

    summary = {
        "dataset": "validmem_v1.1",
        "n_cases": len(cases),
        "thresholds": THRESHOLDS,
        "model": em.EVAL_MODEL,
        "results": {},
    }

    for tau in THRESHOLDS:
        out_file = OUT_DIR / f"tau_{tau:.2f}.json"
        if out_file.exists() and os.environ.get("S7_FORCE", "0") != "1":
            print(f"  τ={tau}: result file already exists at {out_file} — skipping. "
                  f"Set S7_FORCE=1 to re-run.", flush=True)
            with open(out_file) as f:
                summary["results"][f"{tau:.2f}"] = json.load(f)
            continue
        result = run_one_threshold(tau, cases, memories_by_id, all_mem_ids)
        with open(out_file, "w") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"  Saved: {out_file}", flush=True)
        summary["results"][f"{tau:.2f}"] = result

        # Snapshot summary after every τ
        with open(OUT_DIR / "summary.json", "w") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

    # Final summary table
    print("\n" + "=" * 84, flush=True)
    print(
        f"{'τ':<6} {'#cands':>8} {'#sup':>8} {'A%':>7} {'B%':>7} {'C%':>7} "
        f"{'ALL%':>7} {'CRR%':>7} {'EAR%':>7}",
        flush=True,
    )
    print("-" * 84, flush=True)
    for tau in THRESHOLDS:
        key = f"{tau:.2f}"
        if key not in summary["results"]:
            continue
        r = summary["results"][key]
        print(
            f"{key:<6} "
            f"{r.get('total_candidates_all_cases', '-')!s:>8} "
            f"{r.get('total_superseded_all_cases', '-')!s:>8} "
            f"{r['per_part']['A']['D_pct']:>6.2f}% "
            f"{r['per_part']['B']['D_pct']:>6.2f}% "
            f"{r['per_part']['C']['D_pct']:>6.2f}% "
            f"{r['overall']['pct']:>6.2f}% "
            f"{r['CRR_partA']['pct']:>6.2f}% "
            f"{r['EAR_partB']['pct']:>6.2f}%",
            flush=True,
        )
    print("=" * 84, flush=True)

    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nFinal summary: {OUT_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
