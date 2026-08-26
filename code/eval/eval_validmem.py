#!/usr/bin/env python3
"""
Evaluate 4 configs on ValidMem v1.
  A. Baseline: Contriever top-10.
  B. + Two-stage only: entity-aware cosine>0.70 + LLM verification; filter superseded.
  C. + Type-aware only: score = R*(0.6 + 0.1*I + 0.3*T); filter expired.
  D. + Full: B + C.

Reports per-Part SubEM, CRR (Part A), EAR (Part B), Overall.
Saves validmem_eval.json.
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import os
import json
import re
import time
import random
import numpy as np
from pathlib import Path
from collections import defaultdict

from sentence_transformers import SentenceTransformer
from openai import OpenAI

EVAL_API_KEY = os.environ.get("LLM_API_KEY", "")
EVAL_BASE_URL = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
EVAL_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")

DATA_FILE = Path(f"{_REPO}/data/validmem/validmem_preqc.json")
RESULTS_DIR = Path(f"{_REPO}/results")
CACHE_DIR = Path(f"{_REPO}/cache")
SHARED_CACHE = CACHE_DIR / "llm_conflict_cache.json"
JUDGE_CACHE = CACHE_DIR / "validmem_judge_cache.json"
RESULT_FILE = RESULTS_DIR / "validmem_eval.json"

TOP_K = 10
COSINE_THRESHOLD = 0.70
IRRELEVANT_NOISE_K = 15

TYPE_I = {"feedback": 0.85, "user": 0.70, "project-context": 0.55,
          "reference": 0.40, "project-status": 0.70}
TYPE_HL = {"project-status": 3, "reference": 60, "project-context": 90,
           "feedback": 180, "user": 365}

random.seed(42)
llm = OpenAI(api_key=EVAL_API_KEY, base_url=EVAL_BASE_URL)
encoder = SentenceTransformer("facebook/contriever-msmarco")


def encode(texts):
    embs = encoder.encode(texts, batch_size=128, show_progress_bar=False,
                          normalize_embeddings=True)
    return np.array(embs, dtype=np.float32)


def parse_expires_day(expires_at):
    if not expires_at:
        return None
    m = re.match(r"day_?(\d+)", str(expires_at))
    if m:
        return int(m.group(1))
    try:
        return int(expires_at)
    except Exception:
        return None


def is_expired(mem, current_day):
    ed = parse_expires_day(mem.get("expires_at"))
    if ed is not None and current_day > ed:
        return True
    if mem.get("type") == "project-status" and ed is None:
        days_old = current_day - int(mem.get("created_day", 0))
        if days_old > 14:
            return True
    return False


def type_aware_score(sim, mem, current_day):
    I = TYPE_I.get(mem.get("type"), 0.5)
    hl = TYPE_HL.get(mem.get("type"), 90)
    days_old = max(0, current_day - int(mem.get("created_day", 0)))
    T = 2 ** (-days_old / hl)
    return sim * (0.6 + 0.1 * I + 0.3 * T)


def extract_entity_regex(text):
    verb = (r"\b(is|are|was|were|has|have|had|does|did|do|uses|using|use|upgraded|"
            r"migrated|switched|replaced|now|currently|became|changed|set to|"
            r"assigned|reassigned|new|updated|moved|scheduled)\b")
    m = re.search(verb, text, re.IGNORECASE)
    if m:
        return text[:m.start()].strip().lower().rstrip(",").strip()
    return text[:50].lower().strip()


def load_cache(cache_file):
    if cache_file.exists():
        with open(cache_file) as f:
            return json.load(f)
    return {}


def save_cache(cache, cache_file):
    with open(cache_file, "w") as f:
        json.dump(cache, f)


def llm_check_contradiction(fact_a, fact_b, cache, max_retries=3):
    key = f"{fact_a}|||{fact_b}"
    if key in cache:
        return cache[key]
    for attempt in range(max_retries):
        try:
            r = llm.chat.completions.create(
                model=EVAL_MODEL, max_tokens=10, temperature=0.0,
                messages=[{"role": "user", "content": f"""Do these two facts contradict each other (same subject, same attribute, different values)?
Fact A: {fact_a}
Fact B: {fact_b}
Answer YES or NO:"""}]
            )
            a = r.choices[0].message.content.strip().upper()
            result = "YES" in a
            cache[key] = result
            return result
        except Exception:
            time.sleep(2)
    cache[key] = False
    return False


def detect_conflicts(mems, embs, cache_file, threshold=COSINE_THRESHOLD):
    superseded = set()
    if len(mems) < 2:
        return superseded
    entities = []
    for m in mems:
        ce = m.get("conflict_entity")
        entities.append(str(ce).lower().strip() if ce else extract_entity_regex(m["description"]))
    groups = defaultdict(list)
    for i, e in enumerate(entities):
        groups[e].append(i)
    candidates = []
    for e, idxs in groups.items():
        if len(idxs) < 2:
            continue
        subE = embs[idxs]
        sim = np.dot(subE, subE.T)
        for a in range(len(idxs)):
            for b in range(a + 1, len(idxs)):
                if sim[a][b] > threshold and mems[idxs[a]]["description"] != mems[idxs[b]]["description"]:
                    candidates.append((idxs[a], idxs[b]))
    cache = load_cache(cache_file)
    for i, j in candidates:
        if llm_check_contradiction(mems[i]["description"], mems[j]["description"], cache):
            older = i if int(mems[i].get("created_day", 0)) < int(mems[j].get("created_day", 0)) else j
            superseded.add(older)
    save_cache(cache, cache_file)
    return superseded


def retrieve(mems, embs, q_emb, current_day, cfg, superseded):
    sims = np.dot(embs, q_emb)
    if cfg in ("A", "B"):
        scores = sims.copy()
    else:
        scores = np.array([type_aware_score(sims[i], mems[i], current_day) for i in range(len(mems))])
    excluded = set()
    if cfg in ("B", "D"):
        excluded |= superseded
    if cfg in ("C", "D"):
        for i, m in enumerate(mems):
            if is_expired(m, current_day):
                excluded.add(i)
    order = np.argsort(-scores)
    out = []
    for i in order:
        if int(i) in excluded:
            continue
        out.append(int(i))
        if len(out) >= TOP_K:
            break
    return out


def generate_answer(ctx_facts, question):
    ctx = "\n".join(f"- {f}" for f in ctx_facts)
    try:
        r = llm.chat.completions.create(
            model=EVAL_MODEL, max_tokens=80, temperature=0.0,
            messages=[
                {"role": "system", "content": "Answer the user's question using the provided memory facts. If facts conflict, prefer the newer one. If no fact applies or the relevant info is expired/outdated, say so concisely. Keep the answer short."},
                {"role": "user", "content": f"Memory facts:\n{ctx}\n\nQuestion: {question}\nAnswer:"},
            ],
        )
        return r.choices[0].message.content.strip()
    except Exception:
        return ""


def subem(predicted, expected_answers):
    pred = predicted.lower().strip()
    if not pred:
        return False
    if isinstance(expected_answers, str):
        expected_answers = [expected_answers]
    return any(str(ea).lower().strip() in pred for ea in expected_answers if str(ea).strip())


_judge_cache_global = None


def load_judge_cache():
    global _judge_cache_global
    if _judge_cache_global is None:
        if JUDGE_CACHE.exists():
            with open(JUDGE_CACHE) as f:
                _judge_cache_global = json.load(f)
        else:
            _judge_cache_global = {}
    return _judge_cache_global


def save_judge_cache():
    if _judge_cache_global is not None:
        with open(JUDGE_CACHE, "w") as f:
            json.dump(_judge_cache_global, f, ensure_ascii=False)


def judge_correct(pred, expected, wrong_answers, case):
    """LLM judge: returns (bool, keyword).
    `bool`: whether prediction conveys the correct answer.
    `keyword`: terse canonical answer (1-5 words) if correct, else empty string.
    Handles both value-matching and expired/negated cases.
    """
    cache = load_judge_cache()
    pred_norm = (pred or "").strip()[:300]
    exp_norm = (expected or "").strip()[:200]
    wa_norm = [str(w).strip()[:150] for w in (wrong_answers or [])]
    gt_empty = not case.get("ground_truth")
    key = json.dumps({"p": pred_norm, "e": exp_norm, "w": wa_norm, "g": gt_empty,
                      "q": case.get("query", "")[:120]},
                     ensure_ascii=False, sort_keys=True)
    if key in cache:
        entry = cache[key]
        if isinstance(entry, dict):
            return entry.get("ok", False), entry.get("kw", "")
        return bool(entry), ""

    if not pred_norm:
        cache[key] = {"ok": False, "kw": ""}
        return False, ""

    expiry_hint = ""
    if gt_empty:
        expiry_hint = ("\nNote: the expected answer indicates the information is expired / "
                       "no longer valid / not applicable. An acceptable prediction either "
                       "explicitly states that (e.g. 'expired', 'no longer active', 'ended', "
                       "'outdated', '已过期', '不再有效') OR says it has no valid information / "
                       "cannot confirm / no updated data. For such cases, the canonical keyword "
                       "should typically be 'expired'.")

    prompt = f"""Grade this memory-QA prediction.

Question: {case.get('query', '')}
Expected answer: {expected}
Wrong answers (if the prediction conveys any of these as its main answer, it is WRONG): {wrong_answers}
{expiry_hint}

Prediction: {pred_norm}

1) Does the prediction convey the same answer as the expected answer (accept paraphrases, synonyms)?
2) If YES, give ONE terse canonical answer (1-5 words or one short phrase) capturing the answer, e.g. "Costco", "PostgreSQL 15", "expired", "Wednesday 10am", "Dr. 王芳". Prefer the exact value/name/entity when applicable; use "expired" for expired/no-longer-valid cases. If NO, keyword is NONE.

Reply on exactly two lines:
VERDICT: YES|NO
KEYWORD: <short answer or NONE>"""

    for attempt in range(3):
        try:
            r = llm.chat.completions.create(
                model=EVAL_MODEL, max_tokens=40, temperature=0.0,
                messages=[{"role": "user", "content": prompt}]
            )
            text = r.choices[0].message.content.strip()
            ok = False
            kw = ""
            for line in text.splitlines():
                up = line.strip().upper()
                if up.startswith("VERDICT:"):
                    verd = line.split(":", 1)[1].strip().upper()
                    ok = verd.startswith("YES")
                elif up.startswith("KEYWORD:"):
                    v = line.split(":", 1)[1].strip()
                    if v.upper() != "NONE":
                        kw = v.strip('"\'` ')
            cache[key] = {"ok": ok, "kw": kw if ok else ""}
            return ok, kw if ok else ""
        except Exception:
            time.sleep(2)
    fallback = subem(pred_norm, [expected] if expected else [])
    cache[key] = {"ok": fallback, "kw": ""}
    return fallback, ""


def run():
    RESULTS_DIR.mkdir(exist_ok=True)
    with open(DATA_FILE) as f:
        data = json.load(f)
    memories_by_id = {m["mem_id"]: m for m in data["memories"]}
    cases = data["cases"]
    print(f"Loaded {len(memories_by_id)} memories, {len(cases)} cases")

    all_mem_ids = list(memories_by_id.keys())

    totals = {
        "A": {"n": 0, "correct": {c: 0 for c in "ABCD"}, "gt_no_sup": {c: 0 for c in "ABCD"}},
        "B": {"n": 0, "correct": {c: 0 for c in "ABCD"}, "gt_no_exp": {c: 0 for c in "ABCD"}},
        "C": {"n": 0, "correct": {c: 0 for c in "ABCD"}},
        "ALL": {"n": 0, "correct": {c: 0 for c in "ABCD"}},
    }
    per_case = []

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
        random.shuffle(others)
        pool |= set(others[:IRRELEVANT_NOISE_K])

        mems, mem_ids = [], []
        for mid in pool:
            if mid in memories_by_id:
                mems.append(memories_by_id[mid])
                mem_ids.append(mid)
        if not mems:
            continue

        descs = [m["description"] for m in mems]
        embs = encode(descs)
        q_emb = encode([query])[0]

        superseded_local = detect_conflicts(mems, embs, SHARED_CACHE)

        result = {"id": case["id"], "part": part, "subcategory": case.get("subcategory", ""),
                  "configs": {}}
        for cfg in "ABCD":
            idxs = retrieve(mems, embs, q_emb, cd, cfg, superseded_local)
            retrieved_ids = [mem_ids[i] for i in idxs]
            ctx = [mems[i]["description"] for i in idxs]
            ans = generate_answer(ctx, query)
            ok, kw = judge_correct(ans, expected, case.get("wrong_answers", []), case)
            result["configs"][cfg] = {"answer": ans, "correct": ok, "keyword": kw,
                                       "retrieved": retrieved_ids}

            totals[part]["correct"][cfg] += int(ok)
            totals["ALL"]["correct"][cfg] += int(ok)

            if part == "A":
                no_sup = all(rid not in sup_dc for rid in retrieved_ids)
                if ok and no_sup:
                    totals["A"]["gt_no_sup"][cfg] += 1
            if part == "B":
                no_exp = all(rid not in exp_dc for rid in retrieved_ids)
                if ok and no_exp:
                    totals["B"]["gt_no_exp"][cfg] += 1

            time.sleep(0.1)

        totals[part]["n"] += 1
        totals["ALL"]["n"] += 1
        per_case.append(result)

        if (ci + 1) % 20 == 0:
            print(f"[{ci+1}/{len(cases)}] part={part} "
                  f"A={totals['ALL']['correct']['A']} "
                  f"B={totals['ALL']['correct']['B']} "
                  f"C={totals['ALL']['correct']['C']} "
                  f"D={totals['ALL']['correct']['D']}")
            snap = {"partial_at": ci + 1, "totals": totals}
            with open(RESULT_FILE, "w") as f:
                json.dump(snap, f, ensure_ascii=False, indent=2)
            save_judge_cache()

    def pct(c, n):
        return round(100.0 * c / n, 1) if n else 0.0

    summary = {"per_part": {}, "overall": {}, "CRR_partA": {}, "EAR_partB": {}}
    for p in "ABC":
        n = totals[p]["n"]
        summary["per_part"][p] = {"n": n}
        for c in "ABCD":
            summary["per_part"][p][c] = {"correct": totals[p]["correct"][c],
                                          "pct": pct(totals[p]["correct"][c], n)}
    n_all = totals["ALL"]["n"]
    for c in "ABCD":
        summary["overall"][c] = {"correct": totals["ALL"]["correct"][c],
                                  "pct": pct(totals["ALL"]["correct"][c], n_all)}
        summary["CRR_partA"][c] = {"correct": totals["A"]["gt_no_sup"][c],
                                    "pct": pct(totals["A"]["gt_no_sup"][c], totals["A"]["n"])}
        summary["EAR_partB"][c] = {"correct": totals["B"]["gt_no_exp"][c],
                                    "pct": pct(totals["B"]["gt_no_exp"][c], totals["B"]["n"])}

    out = {"dataset_version": data.get("version", "v1"),
           "total_cases": len(cases),
           "summary": summary,
           "per_case": per_case}
    with open(RESULT_FILE, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    save_judge_cache()

    # Distill per-case canonical keywords from judge-correct predictions.
    # These form a terse SubEM-friendly expected_answer for the v2 dataset.
    from collections import Counter
    terse_cases = []
    for case in cases:
        pc = next((p for p in per_case if p["id"] == case["id"]), None)
        kws = []
        if pc:
            for cfg in "ABCD":
                cc = pc["configs"].get(cfg, {})
                if cc.get("correct") and cc.get("keyword"):
                    kws.append(cc["keyword"].strip())
        counter = Counter(k.lower() for k in kws if k)
        top = [kw for kw, _ in counter.most_common()]
        terse_cases.append({
            "id": case["id"],
            "part": case["part"],
            "subcategory": case.get("subcategory", ""),
            "query": case["query"],
            "expected_answer_original": case["expected_answer"],
            "expected_answer_v2": top,
            "wrong_answers": case.get("wrong_answers", []),
            "ground_truth": case.get("ground_truth", []),
            "superseded_decoys": case.get("superseded_decoys", []),
            "expired_decoys": case.get("expired_decoys", []),
            "irrelevant_decoys": case.get("irrelevant_decoys", []),
        })
    terse_out = {
        "version": "v1_terse",
        "derived_from": "validmem_preqc.json",
        "note": "expected_answer_v2 is a list of terse canonical keywords voted from LLM-judge-correct predictions across 4 configs. Use for SubEM evaluation.",
        "memories": data["memories"],
        "cases": terse_cases,
    }
    terse_path = DATA_FILE.parent / "validmem_v1_terse.json"
    with open(terse_path, "w") as f:
        json.dump(terse_out, f, ensure_ascii=False, indent=2)
    print(f"\nWrote terse dataset to {terse_path}")

    print("\n===== SUMMARY =====")
    print(f"{'Part':<8} {'n':>4}  {'A%':>6} {'B%':>6} {'C%':>6} {'D%':>6}")
    for p in "ABC":
        pp = summary["per_part"][p]
        print(f"{p:<8} {pp['n']:>4}  {pp['A']['pct']:>5.1f}% {pp['B']['pct']:>5.1f}% {pp['C']['pct']:>5.1f}% {pp['D']['pct']:>5.1f}%")
    ov = summary["overall"]
    print(f"{'ALL':<8} {n_all:>4}  {ov['A']['pct']:>5.1f}% {ov['B']['pct']:>5.1f}% {ov['C']['pct']:>5.1f}% {ov['D']['pct']:>5.1f}%")
    print("\nCRR (Part A, gt correct & no superseded retrieved):")
    for c in "ABCD":
        v = summary["CRR_partA"][c]
        print(f"  {c}: {v['pct']}% ({v['correct']}/{totals['A']['n']})")
    print("EAR (Part B, gt correct & no expired retrieved):")
    for c in "ABCD":
        v = summary["EAR_partB"][c]
        print(f"  {c}: {v['pct']}% ({v['correct']}/{totals['B']['n']})")


if __name__ == "__main__":
    run()
