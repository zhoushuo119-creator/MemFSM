#!/usr/bin/env python3
"""
cross_llm_validmem_hard.py — Hard-mode cross-LLM evaluation.

Injects 10 same-domain distractor memories into each case's context,
increasing the memory pool from ~3 to ~13 per case. This tests whether
models can find the relevant facts among topically similar noise.

Usage:
  python3 cross_llm_validmem_hard.py <model_key>
  model_key: old, claude, gpt5, gpt4o, qwen3, qwen25, gemini, deepseek, glm5

Output: results/spot_check/crossllm_hard_<model>_v1_1.json
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, sys, time, os, random
from pathlib import Path
from collections import defaultdict

sys.path.insert(0, f"{_REPO}/code/eval")
sys.path.insert(0, f"{_REPO}/code/spot_check")
import eval_validmem as em
from llm_adapter import call

V11_PC = Path(f"{_REPO}/results/validmem/validmem_eval_v1_1_per_case.json")
V11_DATA = Path(f"{_REPO}/data/validmem/validmem.json")
OUT_DIR = Path(f"{_REPO}/results/spot_check")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_KEY = sys.argv[1] if len(sys.argv) > 1 else "old"
N_DISTRACTORS = 10
SEED = 42

OUT = OUT_DIR / f"crossllm_hard_{MODEL_KEY}_v1_1.json"


def build_distractor_pool(data):
    """Pre-build per-domain distractor pools (all memories grouped by domain)."""
    pool = defaultdict(list)
    for m in data["memories"]:
        pool[m.get("domain", "unknown")].append(m)
    return pool


def get_distractors(domain_pool, case_mem_ids, domain, rng):
    """Pick N_DISTRACTORS same-domain memories not in this case."""
    candidates = [m for m in domain_pool.get(domain, [])
                  if m["mem_id"] not in case_mem_ids]
    if len(candidates) <= N_DISTRACTORS:
        return candidates
    return rng.sample(candidates, N_DISTRACTORS)


def gen_answer(ctx_facts, q, model_key):
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    system = ("Answer the user's question using the provided memory facts. "
              "If facts conflict, prefer the newer one (higher day number). "
              "If a fact has an expiration date/period and the current day is past it, "
              "state that the information has expired. "
              "If no relevant fact exists, say so. Keep the answer short.")
    user = f"Memory facts:\n{ctx}\n\nQuestion: {q}\nAnswer:"
    return call(model_key,
                [{"role": "user", "content": user}],
                max_tokens=80, temperature=0.0, system=system)


def main():
    pc = json.load(open(V11_PC))["per_case"]
    data = json.load(open(V11_DATA))
    case_meta = {c["id"]: c for c in data["cases"]}
    mem_by_id = {m["mem_id"]: m for m in data["memories"]}
    domain_pool = build_distractor_pool(data)

    rng = random.Random(SEED)
    print(f"Hard-mode: {MODEL_KEY}, {N_DISTRACTORS} same-domain distractors/case", flush=True)
    print(f"  {len(pc)} cases, {len(data['memories'])} total memories", flush=True)

    per_case_out = []
    t0 = time.time()

    for ci, case in enumerate(pc):
        cid = case["id"]
        meta = case_meta[cid]
        query = meta["query"]
        expected = meta["expected_answer"]
        wrong = meta.get("wrong_answers", [])
        domain = meta.get("domain", "")

        a_retr = case["configs"]["A"]["retrieved"]
        d_retr = case["configs"]["D"]["retrieved"]

        case_all_ids = set(a_retr) | set(d_retr)
        for key in ["ground_truth", "superseded_decoys", "expired_decoys", "irrelevant_decoys"]:
            case_all_ids.update(meta.get(key, []))

        distractors = get_distractors(domain_pool, case_all_ids, domain, rng)
        distractor_descs = [m["description"] for m in distractors]

        # Config A: original retrieved + distractors, shuffled
        ctx_a_orig = [mem_by_id[mid]["description"] for mid in a_retr if mid in mem_by_id]
        ctx_a_hard = ctx_a_orig + distractor_descs
        rng.shuffle(ctx_a_hard)

        # Config D: original retrieved + distractors, shuffled
        ctx_d_orig = [mem_by_id[mid]["description"] for mid in d_retr if mid in mem_by_id]
        ctx_d_hard = ctx_d_orig + distractor_descs
        rng.shuffle(ctx_d_hard)

        ans_a = gen_answer(ctx_a_hard, query, MODEL_KEY)
        ok_a, _ = em.judge_correct(ans_a, expected, wrong, meta)
        time.sleep(0.15)

        ans_d = gen_answer(ctx_d_hard, query, MODEL_KEY)
        ok_d, _ = em.judge_correct(ans_d, expected, wrong, meta)
        time.sleep(0.15)

        per_case_out.append({
            "id": cid, "part": meta["part"],
            "subcategory": meta.get("subcategory", ""),
            "domain": domain,
            "n_context_a": len(ctx_a_hard),
            "n_context_d": len(ctx_d_hard),
            "n_distractors": len(distractors),
            "A_correct": int(ok_a),
            "D_correct": int(ok_d),
            "A_old_correct": int(bool(case["configs"]["A"]["correct"])),
            "D_old_correct": int(bool(case["configs"]["D"]["correct"])),
        })

        if (ci + 1) % 25 == 0:
            n = len(per_case_out)
            cc_a = sum(p["A_correct"] for p in per_case_out)
            cc_d = sum(p["D_correct"] for p in per_case_out)
            elapsed = time.time() - t0
            eta = (len(pc) - (ci + 1)) * (elapsed / (ci + 1))
            print(f"  [{ci+1}/{len(pc)}] {MODEL_KEY} A={cc_a/n*100:.1f}%  D={cc_d/n*100:.1f}%  "
                  f"(ETA {eta/60:.0f}min)", flush=True)
            em.save_judge_cache()

    em.save_judge_cache()

    # Summary
    by_part = defaultdict(lambda: {"A": [], "D": [], "A_o": [], "D_o": []})
    for p in per_case_out:
        for bucket in ("ALL", p["part"]):
            by_part[bucket]["A"].append(p["A_correct"])
            by_part[bucket]["D"].append(p["D_correct"])
            by_part[bucket]["A_o"].append(p["A_old_correct"])
            by_part[bucket]["D_o"].append(p["D_old_correct"])

    summary = {}
    for bucket, v in by_part.items():
        n = len(v["A"])
        summary[bucket] = {
            "n": n,
            f"A_{MODEL_KEY}_pct": round(sum(v["A"]) / n * 100, 2),
            f"D_{MODEL_KEY}_pct": round(sum(v["D"]) / n * 100, 2),
            "A_easy_pct": round(sum(v["A_o"]) / n * 100, 2),
            "D_easy_pct": round(sum(v["D_o"]) / n * 100, 2),
            f"DA_{MODEL_KEY}_pp": round((sum(v["D"]) - sum(v["A"])) / n * 100, 2),
        }

    out = {"version": "v1.1_hard", "model": MODEL_KEY,
           "n_distractors": N_DISTRACTORS, "seed": SEED,
           "n": len(per_case_out),
           "summary": summary, "per_case": per_case_out}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)

    print(f"\n{'='*72}")
    print(f"  HARD MODE: {MODEL_KEY} ValidMem v1.1 (+{N_DISTRACTORS} same-domain distractors)")
    print(f"{'='*72}")
    for part in ["ALL", "A", "B", "C"]:
        if part in summary:
            s = summary[part]
            a_hard = s[f"A_{MODEL_KEY}_pct"]
            d_hard = s[f"D_{MODEL_KEY}_pct"]
            a_easy = s["A_easy_pct"]
            d_easy = s["D_easy_pct"]
            da = s[f"DA_{MODEL_KEY}_pp"]
            print(f"  {part:<5} n={s['n']:>4}  "
                  f"A_hard={a_hard:.1f}% (easy={a_easy:.1f}%)  "
                  f"D_hard={d_hard:.1f}% (easy={d_easy:.1f}%)  "
                  f"Δ={da:+.1f}pp")
    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
