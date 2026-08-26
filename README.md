# MemFSM — Validity Is Not Visibility: A Lifecycle FSM for Agent Memory

<!-- Badge row. Shield-style plain-text badges, no external badge service -->
`EMNLP 2026` `Apache-2.0 (code)` `CC-BY-4.0 (data)` `Python 3.11`

Code and data for the EMNLP 2026 paper *Validity Is Not Visibility: A
Lifecycle FSM for Agent Memory*.

MemFSM is a **training-free, retrieval-side middleware** that gives every
memory item an explicit lifecycle state — Active (A), Superseded (S), Expired
(E), Archived (R) — and gates retrieval on a query-conditioned router: a
`current`-intent query sees only Active items, while a `historical`-intent
query additionally sees Superseded and Archived ones. No model is fine-tuned;
the FSM sits between the store and the reader.

This repository also releases **ValidMem**, a 466-case diagnostic benchmark
for temporally-grounded conflict resolution, under CC-BY-4.0.

## Architecture

Every stored fact carries two orthogonal validity signals: *event-triggered
supersedure* (a newer fact replaced it) and *time-triggered expiry* (its
validity window closed). Crossing the two binary signals yields exactly four
states — the paper's lifecycle vocabulary:

```
                        superseded?
                     no            yes
             ┌────────────────┬──────────────┐
  expired?   │   ACTIVE (A)   │ SUPERSEDED (S)│
     no      │  (valid,timely) │ (replaced)   │
             ├────────────────┼──────────────┤
  expired?   │   EXPIRED (E)   │ ARCHIVED (R)  │
     yes     │  (time-stale)  │ (both)       │
             └────────────────┴──────────────┘
```

A query-conditioned router makes the *visibility* decision per query intent,
mapping each intent to a visible-state set:

| Query intent | Visible states |
|--------------|----------------|
| `current`    | {A} |
| `historical` | {A, S, R}  — expired facts are never visible |

The router *is* two independent filters in the code: a `current`-intent query
drops both superseded and expired facts, while a `historical`-intent query
drops only expired facts (so superseded and archived facts stay retrievable
for traceability). That the two validity signals are orthogonal — and that
`current` and `historical` queries draw *different* visible sets from the same
store — is the paper's core claim: no monotone scalar score with a single
threshold can implement it (Proposition 1 in the paper).

## Results

The headline table is rebuilt offline, dependency-free, from shipped per-case
records (see `repro_v1_1_main_table/`):

| Metric | Value | Source |
|--------|-------|--------|
| Config D vs Config A (Overall) | **+10.94 pp** (95% CI [+6.65, +15.24], p<0.0001) | §1 |
| Config D Overall (A=84.12%, B=73.98%, C=75.00%) | **77.90%** | §1 |
| Config D Conflict Resolution Rate (CRR) | 57.06% | §1 |
| Config D Expiry Awareness Rate (EAR) | 73.98% | §1 |
| Oracle (best-per-part, upper bound) | **80.26%** | §1 |
| LLM backbones evaluated | 10 distinct models + 1 constant judge | §5 |

The cross-LLM suite spans 10 distinct answer models — `claude`, `sonnet`,
`gpt5`, `gpt4o`, `qwen3`, `qwen25`, `deepseek`, `gemini`, `glm5`, `old` —
with `old` (GPT-4o-mini) held constant as the judge. CRR = Conflict
Resolution Rate (Part A denominator, n=170); EAR = Expiry Awareness Rate
(Part B denominator, n=196).

## Quick start

The fastest way to check that the headline table is real, with no API key and
no network:

```bash
cd repro_v1_1_main_table
python3 code/v1_1_main_table.py
diff outputs/validmem_v1_1_main_table.json expected_outputs/validmem_v1_1_main_table.json
```

Both diffs come back empty. That bundle rebuilds the ValidMem main table
(Config × {Part A, Part B, Part C, Overall, CRR, EAR}) from shipped per-case
records using the standard library only. See its own README for the
provenance chain and for an honest caveat about config E's CRR column.

## Layout

```
code/                       55 Python scripts, no package install needed
  eval/         (28)        per-benchmark evaluation drivers
  analysis/     (10)        bootstrap, ablation, figure and aggregation scripts
  spot_check/    (6)        cross-LLM answer-model swaps + the LLM adapter
  efficiency/    (5)        latency and token-cost profiling
  audit/         (4)        dataset audits (temporal ambiguity, decoy sanity)
  baselines/     (2)        MemoryBank official port, BM25 reference

data/
  validmem/                 the ValidMem benchmark (CC-BY-4.0, own README)
    validmem.json           v1.1, post-QC, n=466 — use this one
    validmem_preqc.json     v1, pre-QC, n=470 — for reproducing the QC diff
  freshqa_old_answer_cache_FROZEN.json
  llm_conflict_cache.json

results/                    every JSON this paper reports, per experiment
repro_v1_1_main_table/      offline, dependency-free main-table rebuild
supplementary/              implementation notes
cache/                      runtime caches (created on demand)
run_all.sh                  end-to-end reproduction driver
env.yml                     conda environment
.env.example                every environment variable the code reads
```

## Setup

```bash
conda env create -f env.yml
conda activate memfsm
cp .env.example .env      # then fill in your keys
set -a && . ./.env && set +a
```

All credentials and endpoints come from the environment; nothing is
hard-coded. `.env.example` documents each variable, including the
per-model overrides (`MEMFSM_MODEL_<KEY>`, `MEMFSM_KEY_<KEY>`,
`MEMFSM_BASE_<KEY>`) used by the cross-LLM scripts.

Note on the LLM transport: the paper's runs went through an internal gateway
that fronted all ten models behind one OpenAI-compatible endpoint. That
gateway is not public, so `code/spot_check/llm_adapter.py` routes each model
key to the corresponding vendor API instead. Prompts, decoding parameters,
retrieval sets and the constant judge (GPT-4o-mini) are unchanged; only the
transport differs, so re-running the cross-LLM table against public endpoints
can drift slightly from the published numbers.

### Third-party datasets

ValidMem ships here. The other four benchmarks are not ours to redistribute —
download them from upstream and place them as follows:

| Benchmark | Expected path | Source |
|-----------|---------------|--------|
| LongMemEval | `data/LongMemEval/data/longmemeval_{s,oracle}.json` | upstream LongMemEval release |
| LoCoMo | `data/locomo10.json` | upstream LoCoMo release |
| MemoryAgentBench | `data/memory-agent-bench-main/test_cases/`, plus `data/mab_cr_conflict_resolution.json` for the CR split | upstream MemoryAgentBench release |
| FreshQA | `data/freshqa.csv` | upstream FreshQA release |

A few scripts also expect `data/longmemeval/longmemeval_oracle.json`
(lower-case directory) — the same oracle file, as read by the per-question
LongMemEval driver. `data/chroma_validmem/` is a Chroma index built at
runtime, not a download.

The Graphiti baseline additionally needs a reachable Neo4j instance; set
`NEO4J_URI`, `NEO4J_USER` and `NEO4J_PASSWORD`.

## Reproducing the paper

```bash
bash run_all.sh 2>&1 | tee run_all.log
```

The driver is idempotent: each phase is skipped when its output JSON already
exists, so delete the output to force a re-run. Because `results/` ships
fully populated, a fresh `bash run_all.sh` will skip everything — that is the
intended way to see which artifact backs which claim. Expect roughly a day of
wall-clock and non-trivial API spend for a true from-scratch run.

The phases are: ValidMem headline paired bootstrap (§1), LongMemEval KU
ablation (§2), the MemoryAgentBench scale study (§3), FreshQA staleness (§4),
cross-LLM spot-checks (§5), the efficiency profile (§6), plug-and-play across
three backends (§7), and the router adversarial stress appendix.

## Naming

The benchmark is called **ValidMem**. Some shipped result filenames and JSON
keys retain the internal working name `memorybench` from before the rename;
they are the same artifacts. The **MemoryBank** baseline that appears in the
paper is an unrelated third-party system whose name we preserve unchanged.

## License

Code is released under **Apache-2.0** (`LICENSE`). The ValidMem benchmark in
`data/validmem/` is released under **CC-BY-4.0**
(`data/validmem/LICENSE`).

## Citation

```bibtex
@inproceedings{memfsm2026,
  title     = {Validity Is Not Visibility: A Lifecycle FSM for Agent Memory},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in
               Natural Language Processing (EMNLP)},
  year      = {2026}
}
```
