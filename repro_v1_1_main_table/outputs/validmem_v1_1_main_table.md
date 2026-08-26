# ValidMem v1.1 Main Table (strict eval, n=466)

- **n** = 466 cases (Part_A=170, Part_B=196, Part_C=100)
- **CRR** denominator: Part_A only (n=170)
- **EAR** denominator: Part_B only (n=196)
- All percentages reported to 2 decimals.

## Main accuracy table

| Config | Part A | Part B | Part C | Overall | CRR | EAR |
|---|---:|---:|---:|---:|---:|---:|
| A | 73.53% | 63.27% | 63.00% | **66.95%** | 0.59% | 1.53% |
| B | 85.88% | 64.80% | 61.00% | **71.67%** | 57.06% | 5.10% |
| C | 66.47% | 73.98% | 83.00% | **73.18%** | 0.59% | 73.98% |
| D | 84.12% | 73.98% | 75.00% | **77.90%** | 57.06% | 73.98% |
| E | 81.18% | 71.43% | 80.00% | **76.82%** | 53.53% | 71.43% |

## Counts (raw correct / n) for verification

| Config | Part A | Part B | Part C | Overall | CRR (Part A) | EAR (Part B) |
|---|---:|---:|---:|---:|---:|---:|
| A | 125/170 | 124/196 | 63/100 | 312/466 | 1/170 | 3/196 |
| B | 146/170 | 127/196 | 61/100 | 334/466 | 97/170 | 10/196 |
| C | 113/170 | 145/196 | 83/100 | 341/466 | 1/170 | 145/196 |
| D | 143/170 | 145/196 | 75/100 | 363/466 | 97/170 | 145/196 |
| E | 138/170 | 140/196 | 80/100 | 358/466 | 91/170 | 140/196 |

## Paired bootstrap (10k resamples, seed=42, two-sided p)

| Comparison | Δ | 95% CI | p_2s |
|---|---:|:---|---:|
| D vs A (Overall) | +10.94pp | [+6.65, +15.24] | p_2s=0.0000 *** |
| B vs A (Overall) | +4.72pp | [+1.93, +7.73] | p_2s=0.0002 *** |
| C vs A (Overall) | +6.22pp | [+2.36, +10.30] | p_2s=0.0028 ** |
| D vs B (Overall) | +6.22pp | [+2.79, +9.66] | p_2s=0.0002 *** |
| D vs C (Overall) | +4.72pp | [+1.93, +7.51] | p_2s=0.0006 *** |
| E vs D (Overall) | -1.07pp | [-3.00, +0.86] | p_2s=0.3162 n.s. |
| ORACLE vs D | +2.36pp | [+0.64, +4.29] | p_2s=0.0134 * |

## Part-best (oracle target)

| Part | Best config | Accuracy |
|---|---|---:|
| Part_A | B | 85.88% |
| Part_B | C | 73.98% |
| Part_C | C | 83.00% |
| **Oracle (Overall)** | best-per-Part | **80.26%** |