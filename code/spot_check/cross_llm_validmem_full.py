#!/usr/bin/env python3
"""
P2/P3: cross-LLM full ValidMem v1.1 evaluation.

Re-runs A and D answer generation under 5 LLMs (claude, gpt5, qwen3, gemini,
deepseek), keeping retrieval set + judge LLM (old) constant for fair Δ.

Usage:
  python3 cross_llm_validmem_full.py <model_key>
  e.g. python3 cross_llm_validmem_full.py claude

Each run produces:
  spot_check_validmem_<model>_full_v1_1.json

Note: this is *answer-LLM* swap only. Retrieval (entity grouping, embedding,
top-k, conflict detection) stays deterministic and reused from the existing
v1.1 per_case file.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, sys, time, os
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

MODEL_KEY = sys.argv[1] if len(sys.argv) > 1 else "claude"
OUT = OUT_DIR / f"spot_check_validmem_{MODEL_KEY}_full_v1_1.json"


def gen_answer(ctx_facts, q):
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    system = ("Answer the user's question using the provided memory facts. "
              "If facts conflict, prefer the newer one. If no fact applies or "
              "the relevant info is expired/outdated, say so concisely. Keep the answer short.")
    user = f"Memory facts:\n{ctx}\n\nQuestion: {q}\nAnswer:"
    return call(MODEL_KEY,
                 [{"role": "user", "content": user}],
                 max_tokens=80, temperature=0.0, system=system)


def main():
    pc = json.load(open(V11_PC))["per_case"]
    data = json.load(open(V11_DATA))
    case_meta = {c["id"]: c for c in data["cases"]}
    mem_by_id = {m["mem_id"]: m for m in data["memories"]}
    print(f"Re-running A and D with {MODEL_KEY} on {len(pc)} cases", flush=True)

    per_case_out = []
    t0 = time.time()
    for ci, case in enumerate(pc):
        cid = case["id"]
        meta = case_meta[cid]
        query = meta["query"]
        expected = meta["expected_answer"]
        wrong = meta.get("wrong_answers", [])
        a_retr = case["configs"]["A"]["retrieved"]
        d_retr = case["configs"]["D"]["retrieved"]
        ctx_a = [mem_by_id[mid]["description"] for mid in a_retr]
        ctx_d = [mem_by_id[mid]["description"] for mid in d_retr]

        ans_a = gen_answer(ctx_a, query)
        ok_a, _ = em.judge_correct(ans_a, expected, wrong, meta)
        time.sleep(0.15)
        ans_d = gen_answer(ctx_d, query)
        ok_d, _ = em.judge_correct(ans_d, expected, wrong, meta)
        time.sleep(0.15)

        per_case_out.append({
            "id": cid, "part": meta["part"],
            "subcategory": meta.get("subcategory", ""),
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
                  f"({elapsed/(ci+1):.1f}s/case, ETA {eta/60:.0f}min)", flush=True)
            em.save_judge_cache()
            # Periodic checkpoint dump
            checkpoint = {"version": "v1.1", "model": MODEL_KEY,
                          "n_done": n, "per_case": per_case_out}
            json.dump(checkpoint, open(OUT.with_suffix(".checkpoint.json"), "w"),
                      ensure_ascii=False, indent=2)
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
            f"A_{MODEL_KEY}_pct": sum(v["A"]) / n * 100,
            f"D_{MODEL_KEY}_pct": sum(v["D"]) / n * 100,
            "A_old_pct": sum(v["A_o"]) / n * 100,
            "D_old_pct": sum(v["D_o"]) / n * 100,
            f"DA_{MODEL_KEY}_pp": (sum(v["D"]) - sum(v["A"])) / n * 100,
            "DA_old_pp": (sum(v["D_o"]) - sum(v["A_o"])) / n * 100,
        }
    out = {"version": "v1.1", "model": MODEL_KEY, "n": len(per_case_out),
           "judge": "gpt-4o-mini (old)", "summary": summary, "per_case": per_case_out}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)

    print(f"\n{'='*72}")
    print(f"  P2/P3: {MODEL_KEY} full ValidMem v1.1 (n={len(per_case_out)})")
    print(f"{'='*72}")
    for part in ["ALL", "A", "B", "C"]:
        if part in summary:
            s = summary[part]
            print(f"  {part:<5} n={s['n']:>4}  "
                  f"{MODEL_KEY} A={s[f'A_{MODEL_KEY}_pct']:.2f}%  D={s[f'D_{MODEL_KEY}_pct']:.2f}%  "
                  f"Δ={s[f'DA_{MODEL_KEY}_pp']:+.2f}pp  |  "
                  f"old A={s['A_old_pct']:.2f}%  D={s['D_old_pct']:.2f}%  "
                  f"Δ={s['DA_old_pp']:+.2f}pp")
    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
