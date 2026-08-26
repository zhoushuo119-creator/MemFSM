#!/usr/bin/env python3
"""
audit_temporal_ambiguity.py — find Part B/C ValidMem cases whose queries
depend on subjective time scale ("recently", "lately", "currently", "soon",
"these days", "for now", "still" in vague-time context) rather than on
objective current_day vs memory timestamps.

Output:
  - summary: total ambiguous, DELETE/REWRITE/APPENDIX_ONLY counts
  - markdown table per case
  - final recommendation
"""
from pathlib import Path as _Path
_REPO = str(_Path(__file__).resolve().parents[2])
import json, re
from pathlib import Path
from collections import Counter

DATA = Path(f"{_REPO}/data/validmem/validmem_preqc.json")
OUT = Path(f"{_REPO}/results/paper/temporal_ambiguity_audit.md")

# Word-boundary regex per trigger; "still" is checked but classified
# more conservatively (only flagged when temporal context is vague)
TRIGGERS_HARD = [
    r"\brecently\b", r"\blately\b", r"\bcurrently\b", r"\bsoon\b",
    r"\bthese\s+days\b", r"\bfor\s+now\b", r"\bnowadays\b",
    r"\b(?:in\s+)?the\s+past\s+(?:few|couple|several|recent)\b",
    r"\bthe\s+other\s+day\b", r"\bjust\s+(?:now|then)\b",
    r"\bnow\b",  # may also be vague — review case-by-case
]
TRIGGERS_SOFT = [
    r"\bstill\b",  # only flag when paired with vague temporal context
]


def query_ambiguous(query):
    q = query.lower()
    hits = []
    for pat in TRIGGERS_HARD:
        if re.search(pat, q):
            hits.append(re.search(pat, q).group(0))
    for pat in TRIGGERS_SOFT:
        if re.search(pat, q):
            # heuristic: flag "still" only if no concrete time word nearby
            has_concrete = bool(re.search(
                r"\b(today|yesterday|day\s+\d+|week\s+\d+|month|year|\d+\s*(?:day|week|month|year))\b",
                q))
            if not has_concrete:
                hits.append("still*")
    return hits


def suggest_action(case, hits):
    """Decide DELETE / REWRITE / APPENDIX_ONLY based on hits + case context."""
    # If multiple hard triggers + the GT depends on the LLM's interpretation
    # of "recently": DELETE (no objective answer).
    # If single trigger + the case can be rewritten with a concrete window
    # (e.g., "in the past 7 days"): REWRITE.
    # If trigger is borderline / case has special pedagogical value:
    # APPENDIX_ONLY.
    if len(hits) >= 2:
        return "DELETE"
    primary = hits[0] if hits else ""
    # Soft "still*" cases are usually borderline
    if "*" in primary:
        return "APPENDIX_ONLY"
    # Hard temporal vagueness in B/C with no clear rewrite path → DELETE
    if primary in ("recently", "lately", "soon", "for now", "nowadays",
                    "these days", "the other day", "just now", "just then"):
        return "DELETE"
    if primary == "currently":
        # "currently" in ValidMem is usually answerable with current_day
        # so REWRITE to "as of day X" or "right now (day X)"
        return "REWRITE"
    if primary == "now":
        # vague but could be rewritten to "as of day X"
        return "REWRITE"
    return "APPENDIX_ONLY"


def rewrite_suggestion(query, primary_hit):
    """Return suggested concrete rewrite if action is REWRITE."""
    if primary_hit == "currently":
        # replace "currently" with "as of day {current_day}" placeholder
        return re.sub(r"\bcurrently\b", "as of day {current_day}",
                       query, flags=re.I)
    if primary_hit == "now":
        return re.sub(r"\bnow\b", "as of day {current_day}",
                       query, flags=re.I)
    return ""


def main():
    data = json.load(open(DATA))
    cases = data["cases"]
    print(f"Loaded {len(cases)} cases", flush=True)

    pb = [c for c in cases if c["part"] == "B"]
    pc = [c for c in cases if c["part"] == "C"]
    print(f"  Part B: {len(pb)}, Part C: {len(pc)}", flush=True)

    flagged = []
    for c in pb + pc:
        q = c["query"]
        hits = query_ambiguous(q)
        if not hits:
            continue
        action = suggest_action(c, hits)
        primary = hits[0]
        rw = rewrite_suggestion(q, primary)
        flagged.append({
            "case_id": c["id"],
            "part": c["part"],
            "subcategory": c.get("subcategory", ""),
            "current_day": c.get("current_day"),
            "query": q,
            "expected_answer": c.get("expected_answer"),
            "wrong_answers": c.get("wrong_answers", []),
            "hits": hits,
            "primary_trigger": primary,
            "action": action,
            "rewrite_if_needed": rw,
            "ground_truth": c.get("ground_truth", []),
        })

    actions = Counter(f["action"] for f in flagged)
    print(f"\n=== Summary ===", flush=True)
    print(f"  Total ambiguous: {len(flagged)}", flush=True)
    print(f"  DELETE:         {actions['DELETE']}", flush=True)
    print(f"  REWRITE:        {actions['REWRITE']}", flush=True)
    print(f"  APPENDIX_ONLY:  {actions['APPENDIX_ONLY']}", flush=True)

    # By trigger
    triggers = Counter(f["primary_trigger"] for f in flagged)
    print(f"\n  By primary trigger:", flush=True)
    for tg, n in triggers.most_common():
        print(f"    {tg:<20} {n}", flush=True)

    # Specifically TC-B-0109
    print(f"\n=== TC-B-0109 specific check ===", flush=True)
    tc_b_0109 = next((c for c in cases if c["id"] == "TC-B-0109"), None)
    if tc_b_0109:
        hits109 = query_ambiguous(tc_b_0109["query"])
        action109 = suggest_action(tc_b_0109, hits109) if hits109 else "OK (no trigger)"
        print(f"  query: {tc_b_0109['query']}", flush=True)
        print(f"  current_day: {tc_b_0109.get('current_day')}", flush=True)
        print(f"  expected: {tc_b_0109.get('expected_answer')}", flush=True)
        print(f"  hits: {hits109}", flush=True)
        print(f"  action: {action109}", flush=True)

    # Markdown table
    rows = ["| case_id | part | query | trigger | why ambiguous | action | rewrite |",
            "|---|---|---|---|---|---|---|"]
    for f in flagged:
        why = f"depends on subjective '{f['primary_trigger']}' rather than objective current_day"
        rw = f["rewrite_if_needed"] or "—"
        # Truncate query for readability
        q = f["query"]
        if len(q) > 90:
            q = q[:87] + "..."
        rw_short = rw if len(rw) <= 90 else rw[:87] + "..."
        rows.append(f"| {f['case_id']} | {f['part']} | {q} | {f['primary_trigger']} "
                    f"| {why} | {f['action']} | {rw_short} |")

    md = []
    md.append(f"# ValidMem Temporal Ambiguity Audit\n")
    md.append(f"**Source**: `{DATA}`")
    md.append(f"**Scope**: Part B (n={len(pb)}) + Part C (n={len(pc)})\n")
    md.append(f"## Summary\n")
    md.append(f"- Total ambiguous cases flagged: **{len(flagged)}** "
               f"(of {len(pb)+len(pc)} = {len(flagged)/(len(pb)+len(pc))*100:.1f}%)")
    md.append(f"- DELETE: **{actions['DELETE']}**")
    md.append(f"- REWRITE: **{actions['REWRITE']}**")
    md.append(f"- APPENDIX_ONLY: **{actions['APPENDIX_ONLY']}**")
    md.append("")
    md.append(f"### Hits by trigger word\n")
    md.append("| trigger | count |")
    md.append("|---|---:|")
    for tg, n in triggers.most_common():
        md.append(f"| `{tg}` | {n} |")
    md.append("")
    md.append(f"### Detailed flagged cases\n")
    md.extend(rows)
    md.append("")

    # Recommendation block
    md.append(f"## Recommendation\n")
    if len(flagged) == 0:
        md.append("No ambiguous queries detected. Main benchmark is clean on temporal ambiguity.")
    elif len(flagged) <= 5:
        md.append(f"Only {len(flagged)} cases flagged — small enough to manually rewrite or move to appendix. "
                  f"Recommend handling all of them before re-running headline numbers; "
                  f"the impact on aggregate is small but reviewers will still spot them.")
    else:
        md.append(f"**{len(flagged)} cases flagged** — recommended action:")
        md.append(f"")
        md.append(f"1. **Delete the {actions['DELETE']} DELETE cases** from main benchmark; their")
        md.append(f"   correct answers depend on subjective time scale, so any system can be made")
        md.append(f"   right or wrong by tweaking what 'recently' means.")
        md.append(f"2. **Rewrite the {actions['REWRITE']} REWRITE cases** to use concrete time")
        md.append(f"   windows (e.g., 'as of day X' or 'in the past 7 days').")
        md.append(f"3. **Move the {actions['APPENDIX_ONLY']} APPENDIX_ONLY cases** to a")
        md.append(f"   robustness appendix — keep them as borderline tests, but don't include")
        md.append(f"   them in headline accuracy.")
        md.append(f"")
        md.append(f"After cleaning, **re-run** Config A/B/C/D/E paired bootstrap on the")
        md.append(f"cleaned subset and update headline numbers in `results_summary.md`.")

    OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved markdown to: {OUT}", flush=True)

    # Also save JSON for downstream programmatic use
    json_out = OUT.with_suffix(".json")
    json.dump({
        "summary": {
            "total_flagged": len(flagged),
            "by_action": dict(actions),
            "by_trigger": dict(triggers),
        },
        "flagged": flagged,
    }, open(json_out, "w"), indent=2, ensure_ascii=False)
    print(f"Saved structured JSON to: {json_out}", flush=True)


if __name__ == "__main__":
    main()
