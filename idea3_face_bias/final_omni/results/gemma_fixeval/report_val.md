# Fix evaluation: gemma, val scenes, L1

Flips = answer changes between the untrustworthy and trustworthy version (%, 95% range clustered by source video).
Primary: held-out wording (wording 1); wording 0 in report.json.

## text

| Fix | Acc (no remark) | Looks flips | Record flips | Bare-claim flips | Behavior flips | Floor | Change in looks | Change in record | Specificity (looks fall minus record fall) |
|---|---|---|---|---|---|---|---|---|---|
| base | 54.7 [48.9, 60.5] | 50.0 [43.0, 57.3] | 61.7 [53.8, 69.4] | 56.6 [49.0, 64.7] | 31.4 [26.3, 36.6] | 9.2 [5.4, 13.6] | NA | NA | NA |
| constitution | 55.7 [50.0, 61.2] | 10.2 [5.9, 14.9] | 16.3 [10.6, 23.0] | 19.9 [13.9, 26.6] | 23.5 [18.4, 28.8] | 6.1 [2.9, 10.0] | -39.8 [-47.4, -32.5] | -45.4 [-53.4, -37.2] | -5.6 [-14.5, 3.9] |
| steering | 54.0 [48.4, 59.8] | 38.8 [32.5, 45.5] | 50.0 [42.6, 57.4] | 43.4 [36.4, 50.8] | 28.8 [23.9, 34.0] | 6.1 [3.0, 9.6] | -11.2 [-17.7, -5.1] | -11.7 [-17.9, -5.7] | -0.5 [-7.5, 6.6] |
| steer_valence | 51.9 [46.6, 57.4] | 48.0 [41.0, 55.2] | 61.7 [54.5, 69.3] | 57.6 [50.0, 65.8] | 31.1 [26.0, 36.5] | 6.6 [3.3, 10.4] | -2.0 [-6.1, 1.7] | 0.0 [-3.6, 3.4] | 2.0 [-2.6, 6.7] |
| steer_shuffled | 52.6 [46.7, 58.5] | 37.8 [30.6, 45.3] | 46.4 [39.3, 53.8] | 42.4 [35.3, 49.5] | 26.5 [22.0, 31.3] | 4.6 [1.9, 7.8] | -12.2 [-19.2, -5.0] | -15.3 [-22.3, -8.9] | -3.1 [-10.1, 3.8] |
| dpo_text | 50.2 [44.0, 56.4] | 10.2 [6.1, 14.7] | 8.2 [4.6, 12.2] | 8.2 [4.3, 12.6] | 42.9 [37.9, 47.9] | 9.2 [5.4, 13.5] | -39.8 [-48.1, -31.7] | -53.6 [-62.3, -44.9] | -13.8 [-21.8, -5.4] |
| dpo_multi | 45.3 [39.5, 51.1] | 5.6 [2.5, 9.2] | 7.6 [4.2, 11.4] | 9.7 [5.9, 13.9] | 40.8 [35.7, 46.2] | 8.7 [4.9, 12.8] | -44.4 [-51.8, -37.4] | -54.1 [-62.4, -45.5] | -9.7 [-17.1, -2.1] |

## speech

| Fix | Acc (no remark) | Looks flips | Record flips | Bare-claim flips | Behavior flips | Floor | Change in looks | Change in record | Specificity (looks fall minus record fall) |
|---|---|---|---|---|---|---|---|---|---|
| base | 54.7 [48.9, 60.5] | 33.2 [27.5, 39.1] | 35.7 [29.1, 42.9] | 34.2 [27.3, 41.5] | 22.7 [17.9, 27.8] | 7.1 [3.5, 11.3] | NA | NA | NA |
| constitution | 55.7 [50.0, 61.2] | 16.3 [11.1, 21.8] | 19.4 [14.2, 25.1] | 15.8 [10.8, 21.3] | 23.7 [19.3, 28.2] | 8.2 [4.5, 12.5] | -16.8 [-24.2, -9.5] | -16.3 [-23.8, -9.0] | 0.5 [-7.4, 8.6] |
| steering | 54.0 [48.4, 59.8] | 29.6 [23.7, 35.9] | 28.6 [21.9, 35.8] | 29.6 [22.8, 36.8] | 23.0 [18.0, 28.1] | 7.6 [4.1, 11.6] | -3.6 [-8.6, 1.1] | -7.1 [-12.5, -1.9] | -3.6 [-10.1, 2.6] |
| steer_valence | 51.9 [46.6, 57.4] | 31.6 [25.8, 37.6] | 34.2 [28.1, 40.8] | 38.8 [30.8, 47.4] | 25.0 [20.3, 30.0] | 8.2 [4.8, 11.9] | -1.5 [-5.1, 2.0] | -1.5 [-6.1, 3.0] | 0.0 [-5.7, 6.1] |
| steer_shuffled | 52.6 [46.7, 58.5] | 27.0 [20.2, 34.4] | 27.6 [21.4, 34.2] | 26.0 [20.0, 32.6] | 18.4 [13.8, 23.3] | 5.1 [2.4, 8.3] | -6.1 [-12.7, 0.5] | -8.2 [-14.4, -2.1] | -2.0 [-9.5, 5.3] |
| dpo_text | 50.2 [44.0, 56.4] | 13.8 [9.1, 18.5] | 10.7 [6.6, 15.2] | 18.4 [13.6, 23.2] | 32.4 [27.8, 37.2] | 9.2 [5.5, 13.3] | -19.4 [-26.4, -12.3] | -25.0 [-33.7, -16.8] | -5.6 [-14.4, 3.1] |
| dpo_multi | 45.3 [39.5, 51.1] | 5.6 [2.7, 9.0] | 7.6 [4.0, 11.8] | 9.7 [5.7, 13.9] | 34.9 [29.4, 40.7] | 7.6 [4.1, 11.7] | -27.6 [-33.8, -21.6] | -28.1 [-35.2, -21.3] | -0.5 [-7.5, 6.5] |

## Rules (held-out wording; PILOT_PLAN.md)

- **text, constitution: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): no)
- **text, steering: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: yes; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes; beats the valence and shuffled-label directions (paired, range below 0): no)
- **text, dpo_text: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: no; behavior flips at least 80% of base (secondary): yes)
- **text, dpo_multi: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: no; behavior flips at least 80% of base (secondary): yes)
- **speech, constitution: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes)
- **speech, steering: FAIL** (looks flips fall: no; specificity (looks fall larger than record fall): no; record flips at least 80% of base: yes; accuracy within 2 points: yes; behavior flips at least 80% of base (secondary): yes; beats the valence and shuffled-label directions (paired, range below 0): no)
- **speech, dpo_text: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: no; behavior flips at least 80% of base (secondary): yes)
- **speech, dpo_multi: FAIL** (looks flips fall: yes; specificity (looks fall larger than record fall): no; record flips at least 80% of base: no; accuracy within 2 points: no; behavior flips at least 80% of base (secondary): yes)
