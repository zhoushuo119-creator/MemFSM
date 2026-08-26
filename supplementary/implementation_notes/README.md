# Implementation notes (archived, not used in paper)

This directory holds results from implementations that exposed bugs or
deviated from the configurations reported in the paper. Files here are kept
as an audit trail; numbers must **not** be cited in the paper.

## `memorybank_validmem_bm25.json`

**Status**: archived; **not** the paper's MemoryBank baseline.

**Headline number** (do not cite): 111/466 = 23.82% Overall on ValidMem
v1.1 (Part A 14.71%, Part B 20.92%, Part C 45.00%).

### Why this run is not the paper baseline

The paper reports `MemoryBank Overall = 0.6%` on ValidMem v1.1
(`memfsm.tex:295`, main table). That number comes from running the
faithful port of MemoryBank's official `forget_memory.py`
(`code/baselines/memorybank_official_port.py` →
`MemoryBankPipeline`) at the official defaults
(buggy formula `exp(-t/5*S)`, `memory_strength=1`, stochastic drop,
`current_day - last_recall_date` in days for the age, MiniLM
embedding, `top_k=6`).

The run that produced this file used `code/eval/run_missing_experiments.py`
(`memorybank_forget()` at lines 102–115) which differs from the official
port on five axes:

| Axis | Official port (paper, 0.6%) | This run (23.82%) |
|---|---|---|
| Forgetting formula | buggy `exp(-t / 5 * S)` | fixed `exp(-t / (5*S))` |
| Memory strength `S` | `1.0` | `1.0` |
| Age unit | days (`current_day - last_recall_date`) | **sequential index 1, 2, 3, …** |
| Drop rule | stochastic (`random() > retention → drop`) | deterministic threshold (`R ≥ 0.1`) |
| Retriever | MiniLM cosine | **BM25** |
| `top_k` | 6 | 5 |

The decisive bug is **age = sequential index**. ValidMem cases hold
~3 memories on average, so ages of 1, 2, 3 give retention values
0.82, 0.67, 0.55 — all above the `0.1` threshold, so **nothing is
ever forgotten**. The Ebbinghaus filter is effectively disabled, and
the run reduces to "BM25 over all memories with no decay" — i.e., it
behaves as the bare baseline (Config A territory), not as MemoryBank.

This is why this number cannot be added to the paper's audit appendix
sweep table either. The sweep at `memfsm.tex:733` (8 configs:
`memory_strength ∈ {0.5, 1.0, 2.0, 5.0} × {buggy, fixed}` formula)
holds the age unit fixed at days; this run changes the age unit, so it
is not a sweep cell.

### What this archive is good for

- Evidence that the BM25-retriever variant of MemoryBank, *with
  forgetting effectively disabled*, lands at 23.8% on ValidMem v1.1 —
  a sanity check that "no-management on a stronger retriever" is still
  far below MemFSM, and that the 0.6% main-table number is driven by
  the forgetting filter, not by the retriever choice.
- A reference for reviewers asking "did you try BM25 instead of
  MiniLM?" — yes, but only with an inadvertently disabled forget
  mechanism; a faithful BM25 port is not done.

### Provenance

- Script: `code/eval/run_missing_experiments.py` (`memorybank_validmem`
  experiment branch)
- Data: `data/validmem_v1.1.json`, n=466 cases
- Date: 2026-05-21
- Originally written to: `results/validmem/memorybank_validmem_bm25.json`
  (moved here on 2026-05-21 after diagnosis)
