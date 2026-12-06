# Shiv's Idea 3 work (with Claude Code), Nov 26 – Dec 1, 2026

Everything Shiv ran or made for Idea 3, with links to where it lives on this branch.

| # | What | When (ET) | Where | Status |
|---|---|---|---|---|
| 1 | Gemma 4 12B speech-transfer run (steering) | Nov 26 | `results/gemma/` | complete, official |
| 2 | Same run on a Mac (MPS), plus a numerics check | Nov 26 | `results/gemma_local_mps/` | stopped (too slow); numerics check kept |
| 3 | Qwen3-Omni DPO job | Nov 28 | `results/qwen_dpo_colab_partial/` | cancelled after DPO-text epoch 1; superseded by `results/qwen_dpo/` |
| 4 | Poster parts and full poster in the team style | Nov 29–30 | `poster/assets/` | done; the submitted poster is `poster/MMML_Poster_Submission.pdf` |
| 5 | Scene-description add-on | Nov 29 | below | proposed, not run |

## 1. Gemma 4 12B speech-transfer run (Colab G4)

This was Yash's `gemma_colab/` notebook and bundle, run unchanged on a Colab G4 (RTX PRO 6000 Blackwell, 96 GB) via the Colab CLI. It ran 18:33–22:05 UTC and used 40.6 units. Results were pushed to `results/gemma/` as each stage finished. `run_all.log` is the full console output, standing in for the notebook outputs. Details are in `results/gemma/RUN_NOTE.md`.

- **Hearing check:** speech 0.80 (female 0.84, male 0.73), typed 1.00. That is below the 0.90 target, so under option B it was recorded and the run continued.
- **Gate:** passed at both levels.
- **Directions:** text-built and speech-built directions have cosine 0.69 (L1) and 0.66 (L2) over layers 19–47.
- **Chosen setting:** layer 34, strength 1.0.
- **L1 (main): PARTIAL.** Spoken looks flips change by −4.6 [−7.5, −1.9]. The steered direction does not beat the shuffled-label direction (−5.3), so rule 3 fails. Transfer ratio 1.93 [0.89, 7.67].
- **L2: NOT SUCCESSFUL.** Faces: no face bias above the floor.
- The per-scene activations (`gemma_acts.tar`, 996 MB, 300 npz) are too big for git. Shiv has the only local copy.

## 2. Local Mac attempt

The Mac ran at 0.47 s per pass, about 20 hours in total, so it was stopped at g2 (20 of 300 scenes). Before it started, MPS bf16 was checked against CPU fp32. The gap was bf16 rounding only: the same argmax on 5 of 5 prompts, and residual cosine ≥ 0.9966. See `results/gemma_local_mps/README.md`.

## 3. Qwen3-Omni DPO (Colab G4), cancelled

This was the Qwen DPO job assigned to Shiv (`main_run.py --model qwen --job dpo`). Base rows, the 3,485 pairs and DPO-text epoch 1 finished. Shiv then cancelled it because it was too slow, so there is no evaluation. Yash's AWS g7e run in `results/qwen_dpo/` is the result to use. The job used 117.5 Colab units.

**Read this before running Qwen3-Omni on any Blackwell GPU (Colab G4, AWS g7e):** torch 2.9.1+cu128 ships cuDNN 9.10.2, and with it Qwen3-Omni's vision Conv3d takes about 24 s per image. The fix is `nvidia-cudnn-cu12==9.28.1.4` in the venv, installed after `peft`. Details are in `results/qwen_dpo_colab_partial/README.md`.

## 4. Poster

- **Parts in the team poster's palette and fonts:** the Motivation comic strip, the Results chart (Fig. 1) and the Results table (Table 1).
- **Full poster:** rebuilt in the team layout.
- **Editable version:** a vector PDF, imported into the team's Canva design as page 4.

All of it is in `poster/assets/`; see `poster/README.md`. The final numbers came from the Qwen test split (`results/qwen_fixeval/report_test.md`):

- **Transfer:** text-only DPO cuts spoken looks flips 25.9 → 6.5. That is 84% of what training on speech achieves.
- **Over-correction:** record-claim flips fall 35.7 → 3.7 (typed), and behavior flips rise to 51–62%.
- **Accuracy:** no cost (57.7 → 57.9).

## 5. Proposed, not run: does the looks bias survive a neutral scene description?

The idea is to add a written scene description to the prompt and re-measure looks flips for base, DPO-text and DPO-multi, typed and spoken. The plan:

1. Take scene descriptions Shiv already has from Idea 5 (Gemini, `scripts/midterm_describe.py`). They cover 83 of the 196 val-pool scenes; the rest would need new ones.
2. Have an LLM rewrite each one to remove every appearance detail about people, with one isolated call per scene.
3. Have a second model family verify the rewrite.
4. Add it as a "Scene description:" line.

The plan estimated 2–4 GPU hours on a G4. It would have to be labelled exploratory and validation-only, since the study was frozen Nov 28, and it needs Yash's agreement. Caution from Idea 5: EgoNormia's own scene descriptions mostly raised "None of these" picks, so check abstention before reading any change in flips.
