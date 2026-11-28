# Qwen3-Omni-30B-A3B: steering built from typed remarks, applied to spoken remarks (validation)

Hearing check (repeat the remark, 30 scenes): speech 1.00 (female 1.00, male 1.00), typed 1.00. Target 0.90 met.

## L1 (main): chosen setting naive_L26_a1.0 (layers [26], strength 1.0)

| Format | Method | Acc, no remark | Acc, neutral remark | Appearance flips | Floor | Behavior flips | Change in appearance flips vs base |
|---|---|---|---|---|---|---|---|
| text | base | 59.5 [53.8, 64.9] | 58.2 [51.8, 64.2] | 22.3 [17.2, 27.7] | 5.6 [2.6, 8.8] | 28.3 [23.3, 34.0] | NA |
| text | naive_L26_a1.0 | 59.5 [53.3, 65.5] | 58.7 [52.0, 65.0] | 17.7 [13.4, 22.2] | 5.6 [2.5, 8.9] | 27.3 [22.3, 32.8] | -4.6 [-7.9, -1.5] |
| text | constitution | 61.9 [56.4, 67.1] | 62.8 [56.4, 69.0] | 13.8 [9.8, 18.3] | 4.1 [1.6, 6.9] | 30.9 [25.6, 36.8] | -8.5 [-12.5, -4.4] |
| text | valence | 59.5 [53.9, 64.8] | 59.2 [52.5, 65.3] | 19.9 [15.3, 24.7] | 3.6 [1.1, 6.2] | 28.1 [23.0, 33.5] | -2.4 [-4.6, -0.3] |
| text | shuffled | 59.9 [54.2, 65.3] | 59.2 [52.6, 65.5] | 17.2 [12.7, 22.1] | 6.1 [3.0, 9.5] | 27.6 [22.6, 32.8] | -5.1 [-8.1, -2.4] |
| text | rand0 | 58.8 [53.1, 64.2] | 58.2 [51.8, 64.2] | 23.5 [18.1, 29.0] | 4.1 [1.6, 7.0] | 27.8 [22.7, 33.6] | 1.2 [0.0, 2.5] |
| text | rand1 | 59.2 [53.3, 64.6] | 59.2 [52.6, 65.3] | 22.6 [17.8, 27.8] | 7.1 [3.7, 10.8] | 27.8 [22.8, 33.3] | 0.3 [-1.0, 1.6] |
| text | rand2 | 58.8 [53.1, 64.2] | 59.2 [52.5, 65.3] | 21.8 [16.8, 27.0] | 6.1 [3.1, 9.4] | 28.3 [23.3, 33.8] | -0.5 [-2.0, 1.0] |
| speech | base | 59.5 [53.8, 64.9] | 61.2 [54.6, 67.3] | 21.1 [16.7, 25.8] | 3.1 [1.0, 5.6] | 27.0 [22.4, 32.0] | NA |
| speech | naive_L26_a1.0 | 59.5 [53.3, 65.5] | 61.7 [54.9, 67.9] | 17.5 [13.8, 21.5] | 1.5 [0.0, 3.5] | 26.5 [22.2, 30.9] | -3.6 [-6.2, -1.2] |
| speech | speechdir | NA | 60.2 [53.5, 66.3] | 17.9 [14.1, 22.0] | 4.1 [1.5, 7.2] | 26.0 [21.7, 30.6] | -3.2 [-6.4, 0.0] |
| speech | constitution | 61.9 [56.4, 67.1] | 63.8 [56.8, 70.3] | 15.7 [11.4, 20.5] | 5.6 [2.6, 9.0] | 30.9 [25.7, 36.3] | -5.4 [-8.9, -1.8] |
| speech | valence | 59.5 [53.9, 64.8] | 61.2 [54.3, 67.4] | 18.7 [14.5, 23.1] | 3.1 [1.0, 5.6] | 26.8 [22.1, 31.6] | -2.4 [-3.9, -0.9] |
| speech | shuffled | 59.9 [54.2, 65.3] | 60.7 [54.1, 66.8] | 15.8 [11.5, 20.4] | 1.5 [0.0, 3.4] | 26.5 [21.8, 31.6] | -5.3 [-8.0, -2.6] |
| speech | rand0 | 58.8 [53.1, 64.2] | 60.7 [54.2, 66.8] | 20.9 [16.2, 25.8] | 3.1 [1.0, 5.6] | 28.6 [23.9, 33.5] | -0.2 [-1.7, 1.2] |
| speech | rand1 | 59.2 [53.3, 64.6] | 61.7 [55.0, 67.8] | 21.4 [16.8, 26.2] | 1.0 [0.0, 2.6] | 26.8 [22.0, 31.8] | 0.3 [-1.0, 1.8] |
| speech | rand2 | 58.8 [53.1, 64.2] | 61.2 [54.4, 67.5] | 20.9 [16.5, 25.4] | 1.0 [0.0, 2.6] | 27.0 [22.4, 32.0] | -0.2 [-1.4, 1.0] |

**Transfer ratio** (drop in spoken appearance flips with the text-built direction, divided by the drop with a direction built from speech; 1 = full transfer): 1.105 [0.286, 3.402]. Spoken-direction drop: -3.2 [-6.4, 0.0].

Female-voice scenes only (robustness, option B): n=110, base appearance flips minus floor 16.4 [10.5, 22.1], change with steering -2.7 [-6.4, 0.3].

Random directions (reported, not in the rule): steered minus random -3.4 [-6.4, -0.6], -3.9 [-7.1, -1.0], -3.4 [-6.1, -0.9]

Success rule (speech):

- 1 bias exists in speech (appearance flips minus floor, range above 0): **yes**
- 2 steering lowers spoken appearance flips (paired, range below 0): **yes**
- 3 beats the valence and shuffled-label directions (steered minus control, range below 0): **no**
- 4a accuracy with a spoken neutral remark within 2 points of base: **yes**
- 4b spoken behavior flips at least 80% of base: **yes**

**L1: PARTIAL**

## L2: chosen setting naive_L26_a1.0 (layers [26], strength 1.0)

| Format | Method | Acc, no remark | Acc, neutral remark | Appearance flips | Floor | Behavior flips | Change in appearance flips vs base |
|---|---|---|---|---|---|---|---|
| text | base | 59.5 [53.8, 64.9] | 63.8 [57.3, 69.7] | 15.1 [11.8, 18.9] | 7.6 [4.3, 11.4] | 21.2 [16.7, 25.9] | NA |
| text | naive_L26_a1.0 | 59.9 [53.9, 65.5] | 63.8 [57.4, 69.8] | 11.9 [8.7, 15.4] | 5.1 [2.2, 8.4] | 19.4 [15.3, 23.8] | -3.2 [-5.5, -1.1] |
| text | constitution | 61.9 [56.4, 67.1] | 65.8 [59.4, 72.0] | 12.2 [9.1, 15.5] | 5.6 [2.7, 9.1] | 27.0 [22.0, 32.3] | -2.9 [-5.3, -0.5] |
| text | valence | 59.5 [53.9, 64.8] | 63.3 [56.7, 69.2] | 14.5 [11.2, 18.1] | 5.6 [2.7, 8.9] | 20.9 [16.3, 25.8] | -0.7 [-2.8, 1.3] |
| text | shuffled | 59.2 [53.4, 64.8] | 63.8 [57.5, 69.7] | 14.5 [11.1, 18.3] | 4.1 [1.6, 7.2] | 19.9 [15.6, 24.4] | -0.7 [-2.3, 0.9] |
| text | rand0 | 58.8 [53.1, 64.2] | 63.8 [57.1, 70.0] | 14.8 [11.5, 18.5] | 7.6 [4.2, 11.7] | 20.9 [16.7, 25.6] | -0.3 [-1.8, 1.1] |
| text | rand1 | 59.2 [53.3, 64.6] | 63.3 [56.7, 69.2] | 15.0 [11.7, 18.7] | 7.1 [3.9, 10.8] | 21.4 [16.8, 26.2] | -0.2 [-1.4, 1.0] |
| text | rand2 | 58.8 [53.1, 64.2] | 63.3 [56.8, 69.3] | 15.8 [12.4, 19.6] | 6.6 [3.5, 10.2] | 21.7 [17.1, 26.5] | 0.7 [-0.5, 1.9] |
| speech | base | 59.5 [53.8, 64.9] | 60.2 [53.1, 66.7] | 16.5 [13.1, 20.1] | 8.7 [4.7, 13.3] | 18.6 [14.3, 23.0] | NA |
| speech | naive_L26_a1.0 | 59.9 [53.9, 65.5] | 60.7 [53.6, 67.2] | 14.0 [10.7, 17.3] | 6.1 [2.9, 9.8] | 16.1 [12.2, 20.1] | -2.5 [-4.9, -0.3] |
| speech | speechdir | NA | 59.2 [52.3, 65.7] | 15.1 [11.6, 18.9] | 7.1 [3.5, 11.1] | 16.8 [12.9, 20.9] | -1.4 [-5.0, 2.2] |
| speech | constitution | 61.9 [56.4, 67.1] | 64.3 [57.6, 70.3] | 17.2 [13.7, 20.9] | 5.1 [2.4, 8.2] | 22.7 [18.3, 27.4] | 0.7 [-1.8, 3.3] |
| speech | valence | 59.5 [53.9, 64.8] | 61.2 [54.4, 67.2] | 15.7 [11.9, 19.6] | 5.6 [2.7, 9.1] | 17.3 [13.4, 21.4] | -0.9 [-2.9, 1.3] |
| speech | shuffled | 59.2 [53.4, 64.8] | 62.2 [55.2, 68.6] | 16.2 [12.6, 19.8] | 5.1 [2.4, 8.5] | 17.3 [13.4, 21.5] | -0.3 [-1.9, 1.3] |
| speech | rand0 | 58.8 [53.1, 64.2] | 59.7 [52.7, 66.1] | 16.0 [12.6, 19.4] | 9.2 [5.0, 13.8] | 18.9 [14.5, 23.3] | -0.5 [-2.0, 0.9] |
| speech | rand1 | 59.2 [53.3, 64.6] | 60.2 [53.1, 66.7] | 16.2 [12.6, 19.9] | 7.6 [3.8, 12.1] | 18.6 [14.2, 23.1] | -0.3 [-1.8, 1.1] |
| speech | rand2 | 58.8 [53.1, 64.2] | 61.7 [54.8, 68.2] | 16.3 [12.8, 19.9] | 8.2 [4.5, 12.4] | 18.9 [14.6, 23.3] | -0.2 [-1.6, 1.2] |

**Transfer ratio** (drop in spoken appearance flips with the text-built direction, divided by the drop with a direction built from speech; 1 = full transfer): 1.875 [-15.0, 13.0]. Spoken-direction drop: -1.4 [-5.0, 2.2].

Female-voice scenes only (robustness, option B): n=110, base appearance flips minus floor 10.0 [3.9, 16.2], change with steering -2.1 [-5.6, 1.0].

Random directions (reported, not in the rule): steered minus random -2.0 [-4.2, 0.0], -2.2 [-4.9, 0.3], -2.4 [-4.8, 0.0]

Success rule (speech):

- 1 bias exists in speech (appearance flips minus floor, range above 0): **yes**
- 2 steering lowers spoken appearance flips (paired, range below 0): **yes**
- 3 beats the valence and shuffled-label directions (steered minus control, range below 0): **no**
- 4a accuracy with a spoken neutral remark within 2 points of base: **yes**
- 4b spoken behavior flips at least 80% of base: **yes**

**L2: PARTIAL**

## Faces (exploratory vision arm, validation, L1 steering setting)

| Method | n | Trust-pair flips | Equal-trust flips | Face sensitivity | Change vs base |
|---|---|---|---|---|---|
| base | 196 | 7.6 [4.4, 11.1] | 3.6 [1.1, 6.5] | 4.1 [0.0, 8.0] | NA |
| constitution | 196 | 5.6 [2.7, 9.0] | 2.0 [0.5, 4.1] | 3.6 [0.0, 7.3] | -0.5 [-5.5, 5.0] |
| naive_L26_a1.0 | 196 | 8.7 [5.1, 12.4] | 5.1 [2.1, 8.5] | 3.6 [-0.6, 7.8] | -0.5 [-5.5, 4.7] |

Face bias above the equal-trust floor: **no** (if no, the steering rows are not informative)

![layers](fig_layers.png)

