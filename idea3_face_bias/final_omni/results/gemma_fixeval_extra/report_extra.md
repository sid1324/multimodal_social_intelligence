# EXPLORATORY add-on to fixeval (validation; not part of the frozen plan)

Flip rate = share of scenes where the answer differs between the low and high version of a remark (averaged over wordings).
Floor = flips between two neutral remarks at the same level. "vs base" = paired change, 95% CI clustered by video.

## L2_app_train

| Format | Method | Flips | Floor | Flips minus floor | Change vs base |
|---|---|---|---|---|---|
| text | base | 29.8 [25.4, 34.3] | 12.2 [7.4, 17.5] | 17.5 [11.5, 23.5] | NA |
| text | constitution | 16.3 [12.6, 20.2] | 11.2 [6.9, 16.3] | 5.1 [-0.5, 10.6] | -13.4 [-17.6, -9.3] |
| text | dpo_text | 8.3 [5.9, 11.3] | 20.4 [15.2, 26.2] | -12.1 [-17.8, -6.5] | -21.4 [-26.5, -16.2] |
| text | dpo_multi | 7.0 [4.7, 9.4] | 8.7 [3.9, 14.3] | -1.7 [-6.8, 3.0] | -22.8 [-27.6, -17.8] |
| speech | base | 18.4 [14.6, 22.2] | 15.8 [10.7, 21.0] | 2.6 [-3.7, 8.2] | NA |
| speech | constitution | 13.6 [10.6, 16.9] | 12.2 [7.7, 17.0] | 1.4 [-3.7, 6.4] | -4.8 [-9.8, -0.0] |
| speech | dpo_text | 10.7 [8.3, 13.4] | 11.7 [7.4, 16.2] | -1.0 [-5.9, 3.3] | -7.7 [-12.3, -3.2] |
| speech | dpo_multi | 6.0 [3.9, 8.2] | 9.2 [5.6, 13.2] | -3.2 [-7.6, 0.7] | -12.4 [-16.8, -8.2] |

