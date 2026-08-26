# ValidMem v1.1 — Dataset Card

**ValidMem** is a benchmark for evaluating long-term memory in LLM agents,
with a focus on temporally-grounded conflict resolution. It is the dataset
released alongside the MemFSM paper (EMNLP 2026). Each fact is annotated
along both validity dimensions (event-triggered supersedure and
time-triggered expiry) and each store is queried under both intents
(`current` and `historical`), with credit awarded only when a system
succeeds under both.

## Files

```
validmem/
├── README.md             # this file
├── LICENSE               # CC-BY-4.0
├── validmem.json         # the benchmark (v1.1, post-QC) — use this one
└── validmem_preqc.json   # v1 (pre-QC), for reproducing the QC diff only
```

## Statistics

| Field                      | Value |
|----------------------------|-------|
| Version                    | v1.1 (post-QC) |
| Parent                     | v1 (pre-QC, 470 cases; shipped as `validmem_preqc.json`) |
| Total memories             | 1,393 |
| Total cases                | 466 |
| Part A (event-triggered)   | 170 |
| Part B (time-triggered)    | 196 |
| Part C (mixed)             | 100 |
| Languages                  | Predominantly English: of 466 cases, 439 English-only, 17 Chinese, 10 mixed |
| Format                     | Single JSON, UTF-8 |

## Schema

Top-level:

```json
{
  "version": "v1.1",
  "parent":  "v1",
  "total_memories": 1393,
  "total_cases":    466,
  "parts":   {"A": 170, "B": 196, "C": 100},
  "memories": [ ... ],
  "cases":    [ ... ],
  "v1_1_changes": { ... }   // QC diff vs. v1
}
```

Each **memory** record:

| Field              | Type         | Description |
|--------------------|--------------|-------------|
| `mem_id`           | str          | Stable ID, e.g. `M-A-0002` |
| `domain`           | str          | Scenario domain (e.g. `life_agent`) |
| `type`             | str          | Memory category |
| `description`      | str          | Natural-language fact |
| `created_day`      | int          | Day on which the fact was logged |
| `expires_at`       | int / str / null | Day after which the fact is stale. Four encodings, see the note below |
| `conflict_entity`  | str / null   | Entity being updated (for replacement / supersession) |
| `conflict_attribute` | str / null | Attribute being updated |
| `days_old_at_current` | int       | Age at evaluation time |
| `supersedes`       | str / null   | mem_id this memory overwrites |
| `superseded_by`    | str / null   | mem_id that supersedes this memory |

Each **case** record:

| Field                 | Type        | Description |
|-----------------------|-------------|-------------|
| `id`                  | str         | Case ID, e.g. `TC-A-0001` |
| `part`                | "A"\|"B"\|"C" | Benchmark partition |
| `subcategory`         | str         | Fine-grained label (e.g. `complete_replacement`) |
| `domain`              | str         | Scenario domain |
| `current_day`         | int         | Wall-clock day at query time |
| `query`               | str         | Question presented to the agent |
| `expected_answer`     | str         | Reference answer |
| `wrong_answers`       | list[str]   | Distractor answers (for forced-choice grading) |
| `ground_truth`        | list[str]   | mem_ids that support the expected answer |
| `superseded_decoys`   | list[str]   | mem_ids that should be ignored (overwritten) |
| `expired_decoys`      | list[str]   | mem_ids that should be ignored (timed out) |
| `irrelevant_decoys`   | list[str]   | mem_ids that should be ignored (off-topic) |

## Evaluation

Reference evaluation scripts are released in the companion software package
(`code/eval/eval_validmem*.py`). The canonical headline number is the paired
bootstrap of `D − A` (MemFSM minus a no-memory baseline) on the n=466
post-QC subset; full reproduction is one `bash run_all.sh` away.

## Construction & QC

Memory and case templates were authored by domain annotators and then
filtered through a documented QC pass. The v1 → v1.1 diff is recorded in the
`v1_1_changes` field of `validmem.json` itself: 4 Part B cases deleted
(`TC-B-0086`, `TC-B-0091`, `TC-B-0104`, `TC-B-0109`) and 12 cases rewritten,
taking Part B from 200 to 196 and the total from 470 to 466. Ship both files
and you can reproduce the diff directly. All temporal ambiguities flagged by
the audit (`code/analysis/audit_temporal_ambiguity.py`) have been removed in
v1.1.

## Two things to know before you use this

**`expires_at` is encoded four ways.** Across the 1,393 memories: 814 JSON
`null`, 506 `"day_60"`-style strings, 42 bare numeric strings, and 31 literal
`"null"` strings, which are truthy in every language and mean *no expiry*. A
naive `if m["expires_at"]:` treats those 31 as having an expiry date. The
paper's parser (`parse_expires_day` in `code/eval/eval_validmem.py`) resolves
all four and yields an expiry for 548 of 1,393 memories; use it rather than
reading the field directly. We deliberately did not rewrite this file, since
it is the exact artifact the paper's numbers were computed from.

**69 cases have an empty `ground_truth`, and 12 memories are unreferenced.**
Both are by design. The 69 are all Part B expiry cases whose correct answer
*is* "no longer valid", so no memory supports it; they are 69 of the 196 cases
in the EAR denominator and must not be filtered out. The 12 unreferenced
memories are exactly those of the 4 Part B cases removed in QC, kept so that
v1 and v1.1 share one memory pool.

## Mirror

A HuggingFace mirror with flattened `cases` / `memories` splits (loadable via
`datasets`, with a pre-parsed `expires_day` column) is published alongside
this file. The JSON here is canonical.

## License

Released under **CC-BY-4.0** (see `LICENSE`). Please cite the MemFSM paper
when using this benchmark.

## Naming

This benchmark is called **ValidMem**. The MemoryBank baseline that appears
in the paper is a separate system whose name we preserve unchanged.
