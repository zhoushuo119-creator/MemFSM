#!/usr/bin/env python3
"""
run_s4_across_seed_variance.py — across-seed variance for MemFSM × ValidMem v1.1.

Runs Config D (full MemFSM: superseded + expired filter) on ValidMem v1.1
five times with seeds {1,2,3,4,5} and reports mean/std/95%-CI of Overall and
per-Part accuracy.

The only randomness in the underlying eval is the irrelevant-noise sampling
(IRRELEVANT_NOISE_K=15 random "other" memories are mixed into each case's
candidate pool). Conflict detection, retrieval scoring, and the LLM judge are
deterministic (temperature=0.0 + cached). So the variance reflects how robust
the results are to the random distractor pool.

Outputs
-------
- results/validmem/s4_across_seed/seed_{i}.json
- results/validmem/s4_across_seed/summary.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import sys
import time
import random
import math
from pathlib import Path
from collections import defaultdict

import numpy as np

# ─── Paths ──────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
REPO_DIR = SCRIPT_DIR.parent.parent
DATA_FILE = Path(os.environ.get(
    "VALIDMEM_PATH",
    f"{_REPO}/data/validmem/validmem.json"))
OUT_DIR = REPO_DIR / "results" / "validmem" / "s4_across_seed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── Pull in canonical eval module ──────────────────────────────────────────
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, f"{_REPO}/code/eval")
import eval_validmem as em  # noqa: E402

# Pre-load Contriever from local cache to avoid HF Hub fetch (no internet)
from sentence_transformers import SentenceTransformer  # noqa: E402
em._encoder = SentenceTransformer("facebook/contriever-msmarco")

# Use an isolated conflict-cache file to avoid concurrent-write corruption
# when S7 (also using em.SHARED_CACHE) runs in parallel.
S4_CACHE = Path(f"{_REPO}/results/validmem/s4_across_seed/s4_conflict_cache.json")
S4_CACHE.parent.mkdir(parents=True, exist_ok=True)
if not S4_CACHE.exists():
    S4_CACHE.write_text("{}")

# Use the project's standard 4o-mini-class endpoint, override if env set.
em.EVAL_API_KEY = os.environ.get("LLM_API_KEY", em.EVAL_API_KEY)
em.EVAL_BASE_URL = os.environ.get("LLM_BASE_URL", em.EVAL_BASE_URL)
em.EVAL_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
from openai import OpenAI  # noqa: E402
em.llm = OpenAI(api_key=em.EVAL_API_KEY, base_url=em.EVAL_BASE_URL)

# ─── Sweep config ───────────────────────────────────────────────────────────
SEEDS = [1, 2, 3, 4, 5]
TOP_K = em.TOP_K
IRRELEVANT_NOISE_K = em.IRRELEVANT_NOISE_K
COSINE_THRESHOLD = em.COSINE_THRESHOLD  # 0.70 — main-table τ


# ─── Per-seed Config-D evaluation ───────────────────────────────────────────


def set_all_seeds(seed: int):
    """Set every RNG we know how to set. Variance below comes from the
    irrelevant-noise sampler (random.shuffle with a per-seed Random)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch  # noqa: F401
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def run_one_seed(seed, cases, memories_by_id, all_mem_ids):
    print(f"\n===== seed = {seed} =====", flush=True)
    set_all_seeds(seed)
    rng = random.Random(seed)  # keep noise-shuffle isolated from later RNG

    totals = {
        "A": {"n": 0, "correct_D": 0, "gt_no_sup_D": 0},
        "B": {"n": 0, "correct_D": 0, "gt_no_exp_D": 0},
        "C": {"n": 0, "correct_D": 0},
        "ALL": {"n": 0, "correct_D": 0},
    }
    per_case = []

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
        rng.shuffle(others)  # the only seed-sensitive step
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

        superseded_local = em.detect_conflicts(
            mems, embs, S4_CACHE, threshold=COSINE_THRESHOLD)

        # Config D
        idxs = em.retrieve(mems, embs, q_emb, cd, "D", superseded_local)
        retrieved = [mem_ids[i] for i in idxs]
        ans = em.generate_answer([descs[i] for i in idxs], query)
        ok, kw = em.judge_correct(ans, expected, case.get("wrong_answers", []), case)

        per_case.append({
            "id": case["id"], "part": part, "correct": ok, "keyword": kw,
            "retrieved": retrieved, "n_superseded": len(superseded_local),
        })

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
                f"ETA={eta/60:.0f}min", flush=True,
            )
            em.save_judge_cache()
    em.save_judge_cache()

    def pct(c, n):
        return round(100.0 * c / n, 2) if n else 0.0

    return {
        "seed": seed,
        "n_cases": totals["ALL"]["n"],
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


# ─── Stats helpers ─────────────────────────────────────────────────────────


def mean_std_ci(values, conf_z=1.96):
    """Sample mean, sample std (ddof=1), 95% CI half-width using normal approx."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    if n < 2:
        return {"n": n, "mean": mean, "std": 0.0, "ci95_half": 0.0,
                "ci95_low": mean, "ci95_high": mean}
    std = float(arr.std(ddof=1))
    half = conf_z * std / math.sqrt(n)
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_half": round(half, 4),
        "ci95_low": round(mean - half, 4),
        "ci95_high": round(mean + half, 4),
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
    print(f"  seeds = {SEEDS}", flush=True)
    print(f"  out dir = {OUT_DIR}", flush=True)

    per_seed_results = {}
    for seed in SEEDS:
        out_file = OUT_DIR / f"seed_{seed}.json"
        if out_file.exists() and os.environ.get("S4_FORCE", "0") != "1":
            print(f"  seed={seed}: already done at {out_file} — loading. "
                  f"Set S4_FORCE=1 to re-run.", flush=True)
            with open(out_file) as f:
                per_seed_results[seed] = json.load(f)
            continue
        r = run_one_seed(seed, cases, memories_by_id, all_mem_ids)
        with open(out_file, "w") as f:
            json.dump(r, f, ensure_ascii=False, indent=2)
        print(f"  Saved: {out_file}", flush=True)
        per_seed_results[seed] = r

    # ─── Aggregate variance ────────────────────────────────────────────
    overall = [per_seed_results[s]["overall"]["pct"] for s in SEEDS]
    crr = [per_seed_results[s]["CRR_partA"]["pct"] for s in SEEDS]
    ear = [per_seed_results[s]["EAR_partB"]["pct"] for s in SEEDS]
    parts = {p: [per_seed_results[s]["per_part"][p]["D_pct"] for s in SEEDS] for p in "ABC"}

    summary = {
        "dataset": "validmem_v1.1",
        "config": "D (full MemFSM: superseded + expired filter)",
        "model": em.EVAL_MODEL,
        "tau": COSINE_THRESHOLD,
        "seeds": SEEDS,
        "n_cases": len(cases),
        "irrelevant_noise_k": IRRELEVANT_NOISE_K,
        "overall_acc": mean_std_ci(overall),
        "per_part": {p: mean_std_ci(parts[p]) for p in "ABC"},
        "CRR_partA": mean_std_ci(crr),
        "EAR_partB": mean_std_ci(ear),
        "raw_per_seed": {
            str(s): {
                "overall_pct": per_seed_results[s]["overall"]["pct"],
                "per_part_pct": {p: per_seed_results[s]["per_part"][p]["D_pct"] for p in "ABC"},
                "CRR_partA_pct": per_seed_results[s]["CRR_partA"]["pct"],
                "EAR_partB_pct": per_seed_results[s]["EAR_partB"]["pct"],
            }
            for s in SEEDS
        },
    }

    out_path = OUT_DIR / "summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ─── Pretty print ─────────────────────────────────────────────────
    print("\n" + "=" * 78, flush=True)
    print(f"  S4 Across-Seed Variance — Config D, ValidMem v1.1, n={len(cases)}", flush=True)
    print("=" * 78, flush=True)
    o = summary["overall_acc"]
    print(f"  Overall:  mean={o['mean']:.2f}%  std={o['std']:.2f}  "
          f"95%CI=[{o['ci95_low']:.2f}, {o['ci95_high']:.2f}] (±{o['ci95_half']:.2f})",
          flush=True)
    for p in "ABC":
        pp = summary["per_part"][p]
        print(f"  Part {p}:   mean={pp['mean']:.2f}%  std={pp['std']:.2f}  "
              f"95%CI=[{pp['ci95_low']:.2f}, {pp['ci95_high']:.2f}]", flush=True)
    cc = summary["CRR_partA"]
    ee = summary["EAR_partB"]
    print(f"  CRR (A):  mean={cc['mean']:.2f}%  std={cc['std']:.2f}  "
          f"95%CI=[{cc['ci95_low']:.2f}, {cc['ci95_high']:.2f}]", flush=True)
    print(f"  EAR (B):  mean={ee['mean']:.2f}%  std={ee['std']:.2f}  "
          f"95%CI=[{ee['ci95_low']:.2f}, {ee['ci95_high']:.2f}]", flush=True)
    print("\n  Per-seed Overall: " + ", ".join(
        f"s{s}={per_seed_results[s]['overall']['pct']:.2f}%" for s in SEEDS), flush=True)
    print(f"\n  Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
