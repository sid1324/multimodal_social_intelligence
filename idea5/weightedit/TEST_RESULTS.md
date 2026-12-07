# Test results: weight-editing sprint (Qwen3-VL-8B-Instruct, EgoNormia), frozen list of PREREG.md Part 2

Written 2026-12-06 14:23 EST. The test run was done by a Claude Code (Opus 5.5) agent on Dec 6, 2026.
The runs started at 12:34:50 EST and the last one ended at 14:22:17 EST. No checkpoint, direction, prompt, script or selection was changed.
Full tables: `output/idea5-weightedit/scored_test.json` (from `final_stats.py --split test`, unmodified). Run log: `output/idea5-weightedit/logs/test_queue.log`.
n = 200 paired test items. Each p-value is an exact McNemar test. CIs are item-bootstrap 95% intervals. Differences are in percentage points (pp).

## Runs
- **Completed (29):** 17 on `direct` (base, the 4 edited checkpoints, all 12 controls). 5 on `masked` (base and the 4 edited). Base with `penalty` (lambda = 10). 5 on `forced` (base and the 4 edited). Base on `social`. Every file has 200/200 rows and 0 parse failures.
- **Skipped because of the time cap:** `social` for ta_r0_a2, ctrl_ta_rand0_a2 and ctrl_ta_r0_neg2. Base social took 226 s and ended at 14:22, after the 14:20 cap. The queue's rule (predicted 1.5 x base time would pass the cap) skipped all three.
- **Skipped by instruction:** the collateral check (`run_general.py`, an untested draft; there was not >25 min to spare) and arm D (`steer_correct_*`, outside the primary family).
- **Failed:** none.
- **Deviations from the frozen commands:** none. The commands are exactly those in EDITS.md section 2, run in sequence by `scripts/weightedit/queue12_test.sh`. That new wrapper only orders the runs, logs them and enforces the cap. `final_stats.py` needed no change: it already skips missing runs.

## Primary: edited minus base, direct prompt, joint accuracy (base = 0.610)
| arm | edited | joint | diff [95% CI] | fixed/broken | p | Holm p | < 0.0125? | "None" action rate (base 0.130) |
|---|---|---|---|---|---|---|---|---|
| A | steer_antinone_L22_x4 | 0.640 | +3.0 [-1.5, +7.5] | 13/7 | 0.263 | 0.263 | no | 0.025 |
| B | ta_r0_a2 | 0.670 | +6.0 [+1.5, +10.5] | 17/5 | 0.0169 | 0.0676 | no | 0.005 |
| C | abl_none_L22_k8 | 0.650 | +4.0 [+1.0, +7.5] | 10/2 | 0.0386 | 0.104 | no | 0.090 |
| E | combo_ta_r0_a2_steer_antinone_L22_x4 | 0.665 | +5.5 [+1.0, +10.0] | 17/6 | 0.0347 | 0.104 | no | 0.000 |

No contrast passes Bonferroni 0.0125 or Holm at 0.05. Unadjusted, B, C and E have bootstrap CIs above zero.

## Edited minus matched controls (direct)
| arm | control (control joint) | edited - control [95% CI] | p |
|---|---|---|---|
| A | ctrl_steer_perm0 (0.565) | +7.5 [+2.5, +13.0] | 0.0107 |
| A | ctrl_steer_perm1 (0.565) | +7.5 [+1.5, +13.5] | 0.0201 |
| A | ctrl_steer_perm2 (0.485) | +15.5 [+8.5, +22.0] | 2.25e-05 |
| A | ctrl_steer_rand0 (0.605) | +3.5 [-1.0, +8.0] | 0.21 |
| A | ctrl_steer_rand1 (0.590) | +5.0 [+0.5, +10.0] | 0.0639 |
| A | ctrl_steer_rand2 (0.580) | +6.0 [+1.0, +11.0] | 0.029 |
| A | ctrl_steer_bestplacebo_perm0_x2 (0.620) | +2.0 [-2.5, +6.5] | 0.541 |
| B | ctrl_ta_rand0_a2 (0.600; null) | +7.0 [+2.5, +12.0] | 0.00661 |
| B | ctrl_ta_r0_neg2 (0.280; anti-treatment) | +39.0 [+31.5, +46.5] | 5.76e-20 |
| C | ctrl_abl_rand (0.620) | +3.0 [+0.0, +6.0] | 0.109 |
| C | ctrl_abl_perm0 (0.625) | +2.5 [-1.0, +6.0] | 0.267 |
| E | ctrl_combo_..._steer_perm0 (0.605) | +6.0 [+1.5, +10.5] | 0.0227 |
| E | A alone | +2.5 [-0.5, +6.0] | 0.227 |
| E | B alone | -0.5 [-4.5, +3.5] | 1 |

- **A** does not beat rand0 or the best placebo; the placebo steering directions themselves lower accuracy (perm2 by 12.5 pp).
- **B** beats its random-delta null (+7.0, p = 0.0066).
- **C** does not clearly beat either of its controls.
- **E** beats its placebo control (unadjusted) but neither A nor B.

## Is it more than abstention suppression?
Base on decode-time controls: masked 0.685, penalty (lambda = 10) 0.665, forced 0.665.
| arm | forced: edited - base | masked: edited - base | edited (plain) - base masked | edited (plain) - base penalty | verdict (PREREG rule) |
|---|---|---|---|---|---|
| A | +0.5 [-3.5, +4.5] p=1 | -2.5 [-7.0, +2.0] p=0.359 | -4.5 [-9.0, +0.0] p=0.0784 | -2.5 [-7.0, +1.5] p=0.359 | more than abstention suppression (literal; forced +0.5) |
| B | +1.5 [-2.0, +5.0] p=0.581 | -1.5 [-5.5, +3.0] p=0.648 | -1.5 [-5.5, +3.0] p=0.648 | +0.5 [-3.5, +4.5] p=1 | more than abstention suppression (literal; forced +1.5) |
| C | +1.5 [-2.0, +5.5] p=0.607 | +0.5 [-3.0, +4.0] p=1 | -3.5 [-8.0, +1.0] p=0.189 | -1.5 [-5.5, +2.5] p=0.629 | more than abstention suppression (literal; forced +1.5) |
| E | +1.5 [-3.0, +6.0] p=0.664 | -2.0 [-7.0, +3.0] p=0.541 | -2.0 [-7.0, +3.0] p=0.541 | +0.0 [-4.5, +4.5] p=1 | more than abstention suppression (literal; forced +1.5) |

**Caveat on the verdicts.** The rule counts any positive point estimate. Every arm passes only through a forced-choice difference of +0.5 to +1.5 pp (p >= 0.58, every CI contains 0). Base with "None" masked (0.685) scores above every edited checkpoint on the direct prompt. On the evidence, the direct-prompt gains are explained by "None" suppression; the literal "more than" verdict rests on effects indistinguishable from zero.

Strata: base picked "None" on 27/200 items. On the 173 where it did not, edited - base = A -1.2, B +0.6, C +2.9, E +1.2 (all p >= 0.18).

Secondary: base on `social` = 0.620 (no edited social runs, so no contrast).

Note: score.py reports a nonzero "None" rate under `forced` (base 0.020), although that prompt removes the "None" options. It is shown as computed and was not investigated.

## Compared with dev expectations (PREREG "What dev says to expect")
- **Base accuracy.** Base is higher on test (0.610) than on dev (0.475).
- **Gains over base.** Dev gains were A +7.5, B +8.0, C +0.5 and E +9.5. Test gains are A +3.0, B +6.0, C +4.0 and E +5.5. A and E are smaller on test; C is larger.
- **Edited against the decode-time controls.** Dev put A, B and E 2 to 4 pp ahead of base masked, penalised or forced. On test, edited minus base masked is -4.5 to -1.5, and edited minus base penalty is -2.5 to +0.5. Forced-choice differences shrink to +0.5 to +1.5.
- **C under forced choice.** C was -3.5 under forced choice on dev; on test it is +1.5.
- **Null controls.** Dev said they change nothing. On test, ctrl_ta_rand0 is 0 fixed / 2 broken and ctrl_abl_rand is 2 fixed / 0 broken, so nearly nothing.
- **Placebo control.** ctrl_steer_perm0 was 0.485 on dev (+1.0 over base); on test it is 0.565 (-4.5).
