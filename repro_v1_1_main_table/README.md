# ValidMem v1.1 Main Table — Reproducibility Bundle

This directory reproduces the ValidMem main table (Config × {Part A, Part B,
Part C, Overall, CRR, EAR}, n=466) including the paired-bootstrap Δ block and
the Oracle line. It is self-contained: stdlib Python only, no API calls, no
network.

CRR = Conflict Resolution Rate (Part A denominator, n=170).
EAR = Expiry Awareness Rate (Part B denominator, n=196).

## How to verify

```bash
python3 code/v1_1_main_table.py     # writes outputs/*
diff outputs/validmem_v1_1_main_table.json expected_outputs/validmem_v1_1_main_table.json
diff outputs/validmem_v1_1_main_table.md   expected_outputs/validmem_v1_1_main_table.md
```

Both diffs are empty. Requires Python 3 with the standard library only
(`json`, `pathlib`, `collections`); no numpy.

## What each file is

```
code/
  v1_1_main_table.py                      # the table-building script

inputs/
  validmem_eval_v1_1_per_case.json        # n=466 per-case eval (configs A-D plus
                                          # E_ok); the immediate input to the script
  validmem_v1.1.json                      # case metadata: superseded_decoys,
                                          # expired_decoys, irrelevant_decoys per case.
                                          # CRR and EAR are computed against these
                                          # decoy sets.
  validmem_v1_1_paired_bootstrap.json     # paired Δ and ORACLE marginal (10k
                                          # resamples, seed=42); drives the paired-Δ
                                          # block of the table.
  validmem_eval_v2_apr22.json             # pre-QC v1 source (n=470) for configs A-D.
                                          # Included for lineage audit only.
  validmem_fsm.json                       # pre-QC v1 source (n=470) for config E
                                          # (carries E_ok and the retrieved set per
                                          # case). See the E-row caveat below.

expected_outputs/
  validmem_v1_1_main_table.{json,md}      # the reference outputs to diff against
```

## Provenance chain

```
validmem_fsm.json  ────────┐  (E_ok + retrieved, pre-QC v1, n=470)
                           ├─→  QC pass: delete 4 Part B cases, rerun 12 cases
validmem_eval_v2_apr22 ────┤    with rewritten queries, carry the other 454 verbatim
  .json                    │
  (configs A-D, v1 n=470)  ┘                │
                                            ▼
                     validmem_eval_v1_1_per_case.json   (post-QC v1.1, n=466)
                                            │
                                            │ + validmem_v1.1.json (decoy lists)
                                            │ + validmem_v1_1_paired_bootstrap.json
                                            ▼
                                  v1_1_main_table.py
                                            │
                                            ▼
                        validmem_v1_1_main_table.{json, md}
```

The QC script that produces `validmem_eval_v1_1_per_case.json` from the two
v1 files is not included here, because it depends on the full LLM evaluation
stack (see `code/eval/` at the repository root) and will not run standalone.
Its output is shipped directly so that the rest of the chain is verifiable
without an LLM. Likewise, the paired-bootstrap routine that produces
`validmem_v1_1_paired_bootstrap.json` is a separate deterministic 10k-resample
procedure at seed 42; its output JSON is shipped rather than recomputed here.

## E-row caveat — read this before relying on config E's CRR

`v1_1_main_table.py` uses a proxy for config E's retrieved set on the
unchanged Part A and Part B cases:

```python
if cfg == "E" and "E" not in case.get("configs", {}):
    # Unchanged cases: E_ok stored top-level, retrieved NOT stored
    ok = bool(case.get("E_ok", False))
    retr = set()
    if part in ("A", "B"):
        retr = set(case["configs"]["D"]["retrieved"])   # proxied from D
```

The justification is that E is expected to behave like D for `current`-intent
queries, which cover all of Parts A and B by construction; for Parts A and B
`archived_allowed()` is False, so E should retrieve identically to D.

What that means for the numbers:

- **E's accuracy cells** (Part A, Part B, Part C, Overall) do not depend on
  the proxy. They come from `E_ok`, which was evaluated independently
  upstream (`validmem_fsm.json`) and matches the per-case record bit-for-bit
  on all 454 unchanged cases (454 match, 0 mismatch).
- **E's CRR cell** does depend on the proxy. Of the 170 Part A cases, 12 are
  rewritten and carry E's own retrieved set; the other 158 use D's retrieved
  set as a stand-in. If the `archived_allowed == False ⇒ E ≡ D on Part A
  retrieval` invariant holds, the proxy is exact; otherwise E's CRR is biased
  by however much E's actual retrieval diverges from D's on Part A.

To remove the proxy entirely you would either re-run the E pipeline on all
466 cases with retrieved sets saved, or inspect the router to confirm the
invariant. The latter is far cheaper.

## Scope

This bundle covers the main table only. The v1 → v1.1 QC step itself is
documented but not runnable here, and the Oracle per-case computation is not
on the critical path (the script reads the Oracle marginal straight from
`validmem_v1_1_paired_bootstrap.json`).

Note that the τ sweep and the seed-variance experiment report different
numbers for config D, because they are different experiments: the τ sweep
runs a non-default threshold, and the seed-variance run reports a five-seed
average under a different setup. The main-table D row comes from the single
default-τ run captured in `validmem_eval_v1_1_per_case.json`.
