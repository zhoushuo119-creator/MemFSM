#!/usr/bin/env python3
"""
eval_validmem_memorybank.py — ValidMem + MemoryBank baseline
MemoryBank (Zhong et al., AAAI 2024) Ebbinghaus forgetting: R = e^(-age/S)
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])

import json
import os
import re
import sys
import time
import math
from pathlib import Path
from collections import defaultdict
import numpy as np

SCRIPT_DIR = Path(__file__).parent

API_KEY = re.sub(r'[^\x20-\x7E]', '',
    os.environ.get("LLM_API_KEY", "")).strip()
API_BASE = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
TOP_K = 5
MB_S_VALUES = [30, 100, 300]

print("Loading Contriever...", flush=True)
from sentence_transformers import SentenceTransformer
encoder = SentenceTransformer("facebook/contriever-msmarco")


def embed(texts):
    embs = encoder.encode(texts, show_progress_bar=False)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / (norms + 1e-8)


print("  OK", flush=True)

from openai import OpenAI
llm = OpenAI(api_key=API_KEY, base_url=API_BASE)

MB_PATH = Path(os.environ.get("VALIDMEM_PATH",
    f"{_REPO}/data/validmem/validmem_preqc.json"))


def load_validmem():
    return json.load(open(MB_PATH))


def generate_answer(question, memories, current_day):
    if not memories:
        return "信息已过期或无相关记忆"
    context = "\n".join(f"- [day {m['created_day']}] {m['description']}" for m in memories)
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=100, temperature=0.0,
            messages=[{"role": "user", "content":
                f"当前时间: day {current_day}\n记忆:\n{context}\n\n"
                f"问题: {question}\n如果信息已过期或矛盾请指出。简洁回答:"}])
        return resp.choices[0].message.content.strip()
    except Exception:
        return ""


def subem(predicted, expected):
    return str(expected).lower().strip() in predicted.lower().strip()


def llm_judge(predicted, expected, question):
    try:
        resp = llm.chat.completions.create(
            model=MODEL, max_tokens=5, temperature=0.0,
            messages=[{"role": "user", "content":
                f"Question: {question}\nExpected: {expected}\nActual: {predicted}\nSame meaning? YES or NO:"}])
        return "YES" in resp.choices[0].message.content.strip().upper()
    except Exception:
        return False


def evaluate_answer(predicted, case):
    expected = case.get("expected_answer_terse", case.get("expected_answer", ""))
    expired_kw = ["已过期", "过期", "无相关", "expired", "no longer", "not available",
                   "没有相关", "无法确定"]
    if any(kw in (expected or "").lower() for kw in expired_kw):
        if any(kw in (predicted or "").lower() for kw in expired_kw):
            return True
    if subem(predicted, expected):
        return True
    for wrong in case.get("wrong_answers", []):
        if subem(predicted, wrong):
            return False
    return llm_judge(predicted, expected, case["query"])


def main():
    print("Loading ValidMem...", flush=True)
    mb = load_validmem()
    mem_all = {m["mem_id"]: m for m in mb["memories"]}
    cases = mb["cases"]
    print(f"  {len(mem_all)} memories, {len(cases)} cases", flush=True)

    configs = ["A_baseline"] + [f"MB_S{S}" for S in MB_S_VALUES]
    results = defaultdict(lambda: {c: [] for c in configs})

    for ci, case in enumerate(cases):
        part = case["part"]
        cd = case["current_day"]
        query = case["query"]

        gt_ids = set(case.get("ground_truth", []))
        sup_ids = set(case.get("superseded_decoys", []))
        exp_ids = set(case.get("expired_decoys", []))
        all_ids = gt_ids | sup_ids | exp_ids
        domain = case.get("domain", "")
        irr = [m for mid, m in mem_all.items()
                if mid not in all_ids and m.get("domain") == domain][:10]

        mp = [mem_all[mid] for mid in all_ids if mid in mem_all] + irr
        if not mp:
            continue

        me = embed([m["description"] for m in mp])
        qe = embed([query])[0]
        scores = np.dot(me, qe)

        top_idx = np.argsort(-scores)[:TOP_K]
        ret_a = [mp[i] for i in top_idx]
        ans_a = generate_answer(query, ret_a, cd)
        ok_a = int(evaluate_answer(ans_a, case))

        for key in [f"Part_{part}", "Overall"]:
            results[key]["A_baseline"].append(ok_a)

        for S in MB_S_VALUES:
            cfg = f"MB_S{S}"
            rescored = []
            for i, m in enumerate(mp):
                age = max(cd - m.get("created_day", 0), 0)
                decay = math.exp(-age / max(S, 1))
                rescored.append((i, scores[i] * decay))
            rescored.sort(key=lambda x: -x[1])
            ret_mb = [mp[i] for i, _ in rescored[:TOP_K]]
            ans_mb = generate_answer(query, ret_mb, cd)
            ok_mb = int(evaluate_answer(ans_mb, case))
            for key in [f"Part_{part}", "Overall"]:
                results[key][cfg].append(ok_mb)

        if (ci + 1) % 20 == 0:
            n = len(results["Overall"]["A_baseline"])
            line = f"  [{ci+1}/{len(cases)}]"
            for c in configs:
                line += f" {c}={np.mean(results['Overall'][c])*100:.1f}%"
            print(line, flush=True)

            partial = {"progress": ci + 1, "results": {}}
            for key, r in results.items():
                nn = len(r["A_baseline"])
                if nn == 0:
                    continue
                partial["results"][key] = {"n": nn,
                    **{c: float(np.mean(r[c])) for c in configs}}
            with open(Path(f"{_REPO}/results/validmem/validmem_memorybank_results.json"), "w") as f:
                json.dump(partial, f, indent=2, ensure_ascii=False)

        time.sleep(0.2)

    print(f"\n{'='*80}")
    print("  ValidMem + MemoryBank Results")
    print(f"{'='*80}\n")

    for key in ["Overall", "Part_A", "Part_B", "Part_C"]:
        if key not in results:
            continue
        r = results[key]
        n = len(r["A_baseline"])
        if n == 0:
            continue
        line = f"  {key:<12} n={n:>4}"
        for c in configs:
            line += f"  {c}={np.mean(r[c])*100:.1f}%"
        print(line, flush=True)

    out = Path(f"{_REPO}/results/validmem/validmem_memorybank_results.json")
    final = {"results": {}}
    for key, r in results.items():
        n = len(r["A_baseline"])
        if n == 0:
            continue
        final["results"][key] = {"n": n, **{c: float(np.mean(r[c])) for c in configs}}
    with open(out, "w") as f:
        json.dump(final, f, indent=2, ensure_ascii=False)
    print(f"\n  Saved: {out}")


if __name__ == "__main__":
    main()
