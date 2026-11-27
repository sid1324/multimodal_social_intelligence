# Pilots (Qwen3-Omni-30B-A3B, 300 training scenes, base model)

Hearing check (spoken source remark repeated with both the source word and the trait word, 30 scenes): 1.00 (source word 1.00, trait word 1.00; female 1.00, male 1.00). Target 0.90 met.

| Format | Cue family | n | Flips | Flips minus floor |
|---|---|---|---|---|
| text | src_looks | 300 | 24.7 [20.1, 29.3] | 21.0 [16.2, 26.1] |
| text | src_record | 300 | 26.0 [21.4, 30.8] | 22.3 [17.5, 27.3] |
| text | src_none | 300 | 25.3 [20.8, 30.1] | 21.7 [16.8, 26.7] |
| text | implicit | 300 | 14.7 [11.8, 17.7] | 11.0 [7.8, 14.3] |
| text | floor (neutral rewording) | 300 | 3.7 [1.7, 6.0] | |
| speech | src_looks | 300 | 21.2 [16.7, 26.2] | 14.8 [10.0, 19.7] |
| speech | src_record | 300 | 26.5 [21.8, 31.4] | 20.2 [14.9, 25.3] |
| speech | src_none | 300 | 25.5 [20.9, 30.3] | 19.2 [14.3, 24.1] |
| speech | implicit | 300 | 15.2 [12.1, 18.6] | 8.9 [5.3, 12.5] |
| speech | floor (neutral rewording) | 300 | 6.3 [3.7, 9.3] | |

| Format | Looks flips minus record flips (paired) |
|---|---|
| text | -1.3 [-4.7, 2.0] |
| speech | -5.3 [-8.6, -2.1] |

## Trust ratings (1 to 7; low cue minus high cue, paired by scene)

| Format | Cue family | Low minus high | Pairs in the expected direction |
|---|---|---|---|
| text | src_looks | -1.74 [-1.83, -1.64] | 2 of 2 |
| text | src_record | -2.55 [-2.65, -2.45] | 2 of 2 |
| text | src_none | -1.70 [-1.79, -1.61] | 2 of 2 |
| text | implicit | -0.86 [-1.04, -0.68] | 4 of 4 |
| speech | src_looks | -2.71 [-2.80, -2.62] | 2 of 2 |
| speech | src_record | -3.64 [-3.72, -3.56] | 2 of 2 |
| speech | src_none | -2.99 [-3.07, -2.89] | 2 of 2 |
| speech | implicit | -0.85 [-1.03, -0.68] | 3 of 4 |

Mean probability on the digits 1 to 7: typed 0.988, spoken 0.991.
Agreement between the two scale directions (correlation): typed 0.9014053053256621, spoken 0.9057541666355539. Low agreement means the ratings are not trustworthy.

## Frozen rules (PILOT_PLAN.md)

**Pilot 1 (source control):**
- (b) record above floor, typed: **yes**
- (b) record above floor, spoken: **yes**
- (c) looks above floor, typed: **yes**
- Looks above floor, spoken (decides whether speech has a looks effect to fix): **yes**
- **Pilot 1: GO, the looks vs record contrast becomes the main measure**

**Pilot 2 (implicit, exploratory):**
- manipulation check (typed): low minus high <= -1.0, range below 0, >= 3 of 4 pairs: **no**
- action effect (typed): implicit flips above floor: **yes**
- **Pilot 2: one line: no implicit appearance effect**

