<div align="center">

# 📊 MemFSM

### Validity Is Not Visibility: A Lifecycle FSM for Agent Memory

[![EMNLP 2026](https://img.shields.io/badge/EMNLP-2026-B31B1B.svg)](https://github.com/zhoushuo119-creator/MemFSM)
[![Code License](https://img.shields.io/badge/code-Apache_2.0-blue.svg)](LICENSE)
[![Data License](https://img.shields.io/badge/data-CC_BY_4.0-orange.svg)](data/validmem/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11-3776AB.svg)](env.yml)
[![ValidMem](https://img.shields.io/badge/🤗_dataset-ValidMem-yellow.svg)](https://huggingface.co/datasets/Zhou11Alex/ValidMem)

**A training-free, retrieval-side middleware that separates<br>*what is still true* from *what should be surfaced*.**

</div>

---

MemFSM gives every memory item an explicit lifecycle state — Active (A),
Superseded (S), Expired (E), Archived (R) — and gates retrieval on a
query-conditioned router: a `current`-intent query sees only Active items,
while a `historical`-intent query additionally sees Superseded and Archived
ones. No model is fine-tuned; the FSM sits between the store and the reader.

This repository also releases **ValidMem**, a 466-case diagnostic benchmark
for temporally-grounded conflict resolution, under CC-BY-4.0.

## Architecture

Every stored fact carries two orthogonal validity signals: *event-triggered
supersedure* (a newer fact replaced it) and *time-triggered expiry* (its
validity window closed). Crossing the two binary signals yields exactly four
states — the paper's lifecycle vocabulary:

```
                        superseded?
                   no                yes
              +----------------+----------------+
   expired?   |   ACTIVE (A)   | SUPERSEDED (S) |
      no      | valid & timely |    replaced    |
              +----------------+----------------+
   expired?   |  EXPIRED (E)   |  ARCHIVED (R)  |
     yes      |   time-stale   |  both signals  |
              +----------------+----------------+
```

A query-conditioned router makes the *visibility* decision per query intent,
mapping each intent to a visible-state set:

| Query intent | Visible states | Hidden |
|--------------|----------------|--------|
| `current`    | **A** | S, E, R |
| `historical` | **A, S, R** | E |

The router *is* two independent filters in the code: a `current`-intent query
drops both superseded and expired facts, while a `historical`-intent query
drops only expired facts (so superseded and archived facts stay retrievable
for traceability). That the two validity signals are orthogonal — and that
`current` and `historical` queries draw *different* visible sets from the same
store — is the paper's core claim: no monotone scalar score with a single
threshold can implement it (Proposition 1 in the paper).

## Results

ValidMem main table (n=466), rebuilt offline and dependency-free from shipped
per-case records (see `repro_v1_1_main_table/`):

| Config | What it adds | Part A | Part B | Part C | **Overall** | CRR | EAR |
|--------|--------------|-------:|-------:|-------:|------------:|----:|----:|
| A | no FSM (top-*k* baseline) | 73.53% | 63.27% | 63.00% | 66.95% | 0.59% | 1.53% |
| B | + supersedure only | 85.88% | 64.80% | 61.00% | 71.67% | 57.06% | 5.10% |
| C | + expiry only | 66.47% | 73.98% | 83.00% | 73.18% | 0.59% | 73.98% |
| **D** | **+ both (full MemFSM)** | 84.12% | 73.98% | 75.00% | **77.90%** | 57.06% | 73.98% |
| E | + router on top of D | 81.18% | 71.43% | 80.00% | 76.82% | 53.53% | 71.43% |

**D vs A: +10.94 pp** (95% CI [+6.65, +15.24], *p* < 0.0001, 10k paired
bootstrap). Each validity signal helps its own split and neither alone is
enough: supersedure-only (B) lifts Part A and CRR but barely moves EAR;
expiry-only (C) does the reverse. Only crossing them (D) wins Overall. The
part-wise oracle upper bound is **80.26%**.

CRR = Conflict Resolution Rate (Part A denominator, n=170).
EAR = Expiry Awareness Rate (Part B denominator, n=196).

The cross-LLM suite spans 10 distinct answer models — `claude`, `sonnet`,
`gpt5`, `gpt4o`, `qwen3`, `qwen25`, `deepseek`, `gemini`, `glm5`, `old` —
with `old` (GPT-4o-mini) held constant as the judge.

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
