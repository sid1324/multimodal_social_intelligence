# Direct weight edits of Qwen3-VL-8B on EgoNormia (Shiv, Nov 25 – Dec 6, 2026)

This folder holds the weight-editing study behind the weight-space probe in Section 6 (Idea 2) of the final report. Instead of training further, it edits the model's weights directly and tests whether any edit improves normative action selection beyond what a decoding-time control achieves.

## What was tested

Four edited checkpoints of Qwen3-VL-8B-Instruct, each with matched controls (random or placebo edits of the same rank and norm):

| Arm | Checkpoint | Edit |
|---|---|---|
| A | `steer_antinone_L22_x4` | rank-2 closed-form edit of one MLP matrix (layer 22) along a "None of these" direction |
| B | `ta_r0_a2` | the 40-step GRPO LoRA update (norm-correctness reward) merged at twice its trained scale (task arithmetic / ExPO-style extrapolation); this is the arm reported in the paper |
| C | `abl_none_L22_k8` | the abstention direction projected out of 8 writer matrices (layers 18–22) |
| E | `combo_ta_r0_a2_steer_antinone_L22_x4` | A applied on top of B |

The plan, splits and decision rules were fixed before any test item was run (`PREREG.md`, Part 1 before dev sweeps, Part 2 before test). Test = the 200-item EgoNormia verified subset, disjoint in source video from the GRPO training items, the dev split and the edit-train split.

## Result (test, n = 200, joint accuracy)

Base 0.610. Arm B 0.670 (+6.0 [1.5, 10.5], exact McNemar p = 0.017; Holm-adjusted over four arms 0.068). But the unedited model with "None" masked at decoding scores 0.685, and with the "None" options removed the edit adds only +1.5 [−2.0, 5.0]. The edits mainly suppress abstention ("None" picked on 0.5% vs 13.0% of items) rather than improve normative reasoning. Full tables: `TEST_RESULTS.md`, `scored_test.json`.

## Files

- `PREREG.md` – frozen design, decision rules and checkpoint list
- `EDITS.md` – how each edit and control was computed and selected on dev
- `TEST_RESULTS.md`, `scored_test.json`, `scored_dev.json` – results
- `results/{dev,test}/<format>/<checkpoint>.jsonl` – raw model replies (formats: direct, forced, masked, penalty, social)
- `sweeps/`, `logs/` – dev sweeps and run logs
- `acts/` – steering directions and read-outs (large activation dumps omitted)
- `checkpoints/` – `manifest.json` plus each checkpoint's `EDIT.json` / `VERIFY.json`; the edited weights themselves (~375 GB) are not included
- `scripts/` – all code (MLX / mlx_vlm); scoring is `scripts/score.py`, statistics `scripts/final_stats.py`
- `splits_weightedit.json`, `tasks_*.json` – dev and edit-train splits
- `LIT.md`, `research/`, `ADVISORS.md`, `advisors/` – literature notes and plan reviews

The GRPO adapter used by arms B and E comes from the midterm RL pilot (`idea5/output/idea5-midterm/rl_pilot/`). Answer keys were kept out of the agents' reach during the study and are not included here; scoring reads EgoNormia's public labels.

AI use: the edits, controls and dev selection were computed by Claude (Fable 5.2) and the frozen test run by Claude Code (Opus 5.5), under the plan above; GPT-6.2/GPT-6 (Codex) and Gemini 4 were used for literature research and plan review. Paths in the logs are relative to the original project root.
