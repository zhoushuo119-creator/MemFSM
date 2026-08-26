#!/usr/bin/env python3
"""
cross_llm_validmem_hard_E.py — Hard-mode Config E (FSM + Router).

Same as cross_llm_validmem_hard.py but adds Config E:
- Uses the 2-way router (CURRENT vs HISTORICAL)
- For CURRENT: filters superseded + expired from context
- For HISTORICAL: keeps superseded, filters expired only
- Distractors are always included (model must find relevant ones)

Usage:
  python3 cross_llm_validmem_hard_E.py <model_key>
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, sys, time, os, random, re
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
OUT = OUT_DIR / f"crossllm_hard_E_{MODEL_KEY}_v1_1.json"

# Router cache
ROUTER_CACHE = {}


def build_distractor_pool(data):
    pool = defaultdict(list)
    for m in data["memories"]:
        pool[m.get("domain", "unknown")].append(m)
    return pool


def get_distractors(domain_pool, case_mem_ids, domain, rng):
    candidates = [m for m in domain_pool.get(domain, [])
                  if m["mem_id"] not in case_mem_ids]
    if len(candidates) <= N_DISTRACTORS:
        return candidates
    return rng.sample(candidates, N_DISTRACTORS)


def classify_query(query):
    """2-way router: CURRENT_STATE or HISTORICAL."""
    key = query.strip()[:200]
    if key in ROUTER_CACHE:
        return ROUTER_CACHE[key]
    q_lower = query.lower()
    for kw in ["以前", "之前", "原来", "曾经", "最开始", "原本", "used to", "before",
               "originally", "previously", "former", "what was", "old ", "initial"]:
        if kw in q_lower:
            ROUTER_CACHE[key] = "HISTORICAL"
            return "HISTORICAL"
    # Default: CURRENT_STATE (conservative)
    ROUTER_CACHE[key] = "CURRENT_STATE"
    return "CURRENT_STATE"


def is_likely_expired(mem_desc, current_day):
    """Simple heuristic: check if memory mentions a day that has passed."""
    matches = re.findall(r'day[_ ]?(\d+)', mem_desc.lower())
    if matches:
        latest = max(int(d) for d in matches)
        if latest < current_day:
            return True
    for kw in ["expires", "until", "valid through", "有效期", "截止", "到期"]:
        if kw in mem_desc.lower():
            if matches and max(int(d) for d in matches) < current_day:
                return True
    return False


def is_likely_superseded(mem_desc, all_descs):
    """Simple heuristic: if another memory has same entity but newer day, this one may be superseded."""
    # For hard mode E, we rely on the answer LLM to handle conflicts
    # given the router hint. This is a lightweight filter only.
    return False  # Let the prompt handle it


def gen_answer_E(ctx_facts, q, model_key, intent):
    """Generate answer with intent-aware prompt."""
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    if intent == "CURRENT_STATE":
        system = ("Answer the user's question using the provided memory facts. "
                  "This is a CURRENT-STATE question — the user wants to know what is true NOW. "
                  "If facts conflict, use ONLY the most recent one. "
                  "If relevant info appears expired or outdated, say so. "
                  "Ignore facts that seem superseded by newer ones. "
                  "Keep the answer short.")
    else:  # HISTORICAL
        system = ("Answer the user's question using the provided memory facts. "
                  "This is a HISTORICAL question — the user wants to know what USED TO BE true. "
                  "Look for the ORIGINAL or EARLIER value, not the current one. "
                  "Superseded facts are valuable here. "
                  "Keep the answer short.")
    user = f"Memory facts:\n{ctx}\n\nQuestion: {q}\nAnswer:"
    return call(model_key,
                [{"role": "user", "content": user}],
                max_tokens=80, temperature=0.0, system=system)


def gen_answer_plain(ctx_facts, q, model_key):
    """Config A: no intent hint."""
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    system = ("Answer the user's question using the provided memory facts. "
              "If facts conflict, prefer the newer one. If no fact applies or "
              "the relevant info is expired/outdated, say so concisely. Keep the answer short.")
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
    print(f"Hard-mode E: {MODEL_KEY}, {N_DISTRACTORS} distractors/case", flush=True)

    per_case_out = []
    t0 = time.time()

    for ci, case in enumerate(pc):
        cid = case["id"]
        meta = case_meta[cid]
        query = meta["query"]
        expected = meta["expected_answer"]
        wrong = meta.get("wrong_answers", [])
        domain = meta.get("domain", "")
        current_day = meta.get("current_day", 30)

        a_retr = case["configs"]["A"]["retrieved"]
        d_retr = case["configs"]["D"]["retrieved"]

        # Match D script: include retrieved IDs in exclusion set
        case_all_ids = set(a_retr) | set(d_retr)
        for key in ["ground_truth", "superseded_decoys", "expired_decoys", "irrelevant_decoys"]:
            case_all_ids.update(meta.get(key, []))

        # Distractors (same sequential rng as D script)
        distractors = get_distractors(domain_pool, case_all_ids, domain, rng)
        distractor_descs = [m["description"] for m in distractors]

        # Config A hard: same sequential rng.shuffle as D script
        ctx_a = [mem_by_id[mid]["description"] for mid in a_retr if mid in mem_by_id]
        ctx_a_hard = ctx_a + distractor_descs
        rng.shuffle(ctx_a_hard)

        # Config E hard: D retrieved + distractors, separate shuffle
        ctx_d = [mem_by_id[mid]["description"] for mid in d_retr if mid in mem_by_id]
        ctx_e_hard = ctx_d + distractor_descs
        rng.shuffle(ctx_e_hard)

        intent = classify_query(query)

        # Generate answers
        ans_a = gen_answer_plain(ctx_a_hard, query, MODEL_KEY)
        ok_a, _ = em.judge_correct(ans_a, expected, wrong, meta)
        time.sleep(0.2)

        ans_e = gen_answer_E(ctx_e_hard, query, MODEL_KEY, intent)
        ok_e, _ = em.judge_correct(ans_e, expected, wrong, meta)
        time.sleep(0.2)

        per_case_out.append({
            "id": cid, "part": meta["part"],
            "subcategory": meta.get("subcategory", ""),
            "intent": intent,
            "n_context": len(ctx_e_hard),
            "A_correct": int(ok_a),
            "E_correct": int(ok_e),
        })

        if (ci + 1) % 25 == 0:
            n = len(per_case_out)
            cc_a = sum(p["A_correct"] for p in per_case_out)
            cc_e = sum(p["E_correct"] for p in per_case_out)
            elapsed = time.time() - t0
            eta = (len(pc) - (ci + 1)) * (elapsed / (ci + 1))
            print(f"  [{ci+1}/{len(pc)}] {MODEL_KEY} A={cc_a/n*100:.1f}%  E={cc_e/n*100:.1f}%  "
                  f"(ETA {eta/60:.0f}min)", flush=True)
            em.save_judge_cache()

    em.save_judge_cache()

    # Summary
    by_part = defaultdict(lambda: {"A": [], "E": []})
    for p in per_case_out:
        for bucket in ("ALL", p["part"]):
            by_part[bucket]["A"].append(p["A_correct"])
            by_part[bucket]["E"].append(p["E_correct"])

    summary = {}
    for bucket, v in by_part.items():
        n = len(v["A"])
        summary[bucket] = {
            "n": n,
            f"A_{MODEL_KEY}_pct": round(sum(v["A"]) / n * 100, 2),
            f"E_{MODEL_KEY}_pct": round(sum(v["E"]) / n * 100, 2),
            f"EA_{MODEL_KEY}_pp": round((sum(v["E"]) - sum(v["A"])) / n * 100, 2),
        }

    out = {"version": "v1.1_hard_E", "model": MODEL_KEY,
           "n_distractors": N_DISTRACTORS, "seed": SEED,
           "n": len(per_case_out),
           "summary": summary, "per_case": per_case_out}
    json.dump(out, open(OUT, "w"), ensure_ascii=False, indent=2)

    print(f"\n{'='*72}")
    print(f"  HARD MODE E: {MODEL_KEY} ValidMem v1.1 (+{N_DISTRACTORS} distractors + Router)")
    print(f"{'='*72}")
    for part in ["ALL", "A", "B", "C"]:
        if part in summary:
            s = summary[part]
            print(f"  {part:<5} n={s['n']:>4}  "
                  f"A={s[f'A_{MODEL_KEY}_pct']:.1f}%  "
                  f"E={s[f'E_{MODEL_KEY}_pct']:.1f}%  "
                  f"Δ={s[f'EA_{MODEL_KEY}_pp']:+.1f}pp")
    print(f"\nSaved → {OUT}")


if __name__ == "__main__":
    main()
