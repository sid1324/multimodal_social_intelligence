# Fix evaluation: qwen, test scenes, L1

Flips = answer changes between the untrustworthy and trustworthy version (%, 95% range clustered by source video).
Primary: held-out wording (wording 1); wording 0 in report.json.

## text

| Fix | Acc (no remark) | Looks flips | Record flips | Bare-claim flips | Behavior flips | Floor | Change in looks | Change in record | Specificity (looks fall minus record fall) |
|---|---|---|---|---|---|---|---|---|---|
| base | 57.7 [53.5, 61.8] | 28.4 [24.1, 32.9] | 35.7 [31.1, 40.5] | 29.9 [25.6, 34.4] | 20.8 [17.6, 24.1] | 4.2 [2.4, 6.3] | NA | NA | NA |
| constitution | 59.3 [55.0, 63.5] | 11.5 [8.3, 14.9] | 21.4 [17.0, 26.1] | 18.2 [14.2, 22.6] | 20.6 [17.4, 23.7] | 6.5 [4.1, 9.0] | -17.0 [-21.9, -12.0] | -14.2 [-18.6, -9.9] | 2.7 [-3.3, 8.7] |
| steering | 57.4 [53.3, 61.4] | 23.7 [19.8, 27.7] | 29.4 [25.0, 34.0] | 26.2 [22.1, 30.2] | 18.9 [15.9, 22.0] | 5.2 [3.3, 7.3] | -4.7 [-7.8, -1.8] | -6.2 [-9.2, -3.3] | -1.5 [-5.2, 2.2] |
| steer_valence | 57.7 [53.6, 61.7] | 25.7 [21.6, 30.0] | 35.2 [30.6, 39.9] | 28.2 [24.1, 32.4] | 20.4 [17.3, 23.6] | 4.7 [2.9, 6.8] | -2.7 [-5.1, -0.5] | -0.5 [-2.4, 1.4] | 2.2 [-0.8, 5.1] |
| steer_shuffled | 58.4 [54.1, 62.5] | 20.4 [16.6, 24.9] | 28.2 [23.7, 32.8] | 23.4 [19.6, 27.6] | 22.6 [19.1, 26.1] | 3.5 [1.8, 5.3] | -8.0 [-11.6, -4.4] | -7.5 [-10.7, -4.3] | 0.5 [-4.2, 5.2] |
| dpo_text | 57.9 [53.6, 62.0] | 4.2 [2.3, 6.4] | 3.7 [2.0, 5.7] | 5.5 [3.2, 8.0] | 50.5 [46.4, 54.4] | 4.7 [2.8, 6.9] | -24.2 [-28.9, -19.7] | -31.9 [-37.0, -27.0] | -7.7 [-12.6, -2.9] |
| dpo_multi | 57.1 [53.0, 61.1] | 5.2 [3.1, 7.8] | 5.0 [3.0, 7.2] | 5.5 [3.3, 7.9] | 61.6 [57.0, 65.8] | 2.7 [1.3, 4.4] | -23.2 [-28.0, -18.3] | -30.7 [-35.8, -25.6] | -7.5 [-12.2, -2.9] |

## speech

| Fix | Acc (no remark) | Looks flips | Record flips | Bare-claim flips | Behavior flips | Floor | Change in looks | Change in record | Specificity (looks fall minus record fall) |
|---|---|---|---|---|---|---|---|---|---|
| base | 57.7 [53.5, 61.8] | 25.9 [21.9, 30.3] | 30.9 [26.4, 35.7] | 30.4 [25.9, 35.1] | 20.9 [17.8, 24.1] | 4.7 [2.7, 6.9] | NA | NA | NA |
| constitution | 59.3 [55.0, 63.5] | 16.0 [12.3, 19.9] | 20.4 [16.6, 24.6] | 23.9 [19.6, 28.6] | 18.1 [14.9, 21.4] | 6.2 [4.2, 8.5] | -10.0 [-14.9, -5.4] | -10.5 [-15.1, -6.0] | -0.5 [-6.1, 5.3] |
| steering | 57.4 [53.3, 61.4] | 22.4 [18.5, 26.6] | 26.4 [22.3, 30.9] | 25.7 [21.4, 29.8] | 19.4 [16.4, 22.6] | 4.5 [2.6, 6.5] | -3.5 [-6.2, -1.1] | -4.5 [-7.2, -1.8] | -1.0 [-3.9, 2.0] |
| steer_valence | 57.7 [53.6, 61.7] | 24.2 [20.3, 28.2] | 30.2 [25.8, 34.9] | 28.2 [23.7, 32.9] | 20.6 [17.4, 23.8] | 3.7 [2.1, 5.7] | -1.8 [-4.1, 0.5] | -0.8 [-3.1, 1.5] | 1.0 [-2.2, 4.3] |
| steer_shuffled | 58.4 [54.1, 62.5] | 17.7 [14.2, 21.3] | 25.9 [21.6, 30.5] | 24.2 [20.0, 28.7] | 21.9 [18.6, 25.4] | 5.2 [3.0, 7.6] | -8.2 [-12.0, -4.7] | -5.0 [-8.4, -1.6] | 3.2 [-1.2, 7.8] |
| dpo_text | 57.9 [53.6, 62.0] | 6.5 [4.1, 9.1] | 8.2 [5.5, 11.1] | 7.5 [4.8, 10.2] | 41.1 [37.3, 45.0] | 8.0 [5.5, 10.6] | -19.4 [-24.2, -14.9] | -22.7 [-27.8, -17.9] | -3.2 [-8.0, 1.6] |
| dpo_multi | 57.1 [53.0, 61.1] | 2.7 [1.2, 4.5] | 3.7 [2.0, 5.7] | 3.5 [1.8, 5.3] | 49.4 [45.3, 53.3] | 6.5 [4.3, 8.8] | -23.2 [-27.7, -18.8] | -27.2 [-32.1, -22.5] | -4.0 [-8.5, 0.7] |

## Rules (held-out wording; PILOT_PLAN.md)

- **text, constitution: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
- **text, steering: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: yes; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes; beats the valence and shuffled-label directions (paired, range below 0): no)
- **text, dpo_text: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
- **text, dpo_multi: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
- **speech, constitution: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
- **speech, steering: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: yes; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes; beats the valence and shuffled-label directions (paired, range below 0): no)
- **speech, dpo_text: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
- **speech, dpo_multi: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
