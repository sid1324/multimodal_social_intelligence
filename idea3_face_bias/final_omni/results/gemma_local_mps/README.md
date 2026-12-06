# Gemma 4 12B on Apple Silicon (MPS): numerics check and aborted local run (Shiv, Nov 26, 2026)

Before the Colab G4 run (`../gemma/`), we tried the Gemma speech-transfer bundle on a Mac (Apple GPU, MPS, bf16). It was stopped at stage g2 (20 of 300 scenes) because it was too slow: 0.47 s per pass, about 20 hours for L1 and L2. **No result from this attempt is used.** The official run is `../gemma/`.

What is worth keeping is the check that **MPS bf16 gives correct Gemma numerics**. An earlier finding was that Qwen3-VL on MPS with bf16 and SDPA attention gives wrong embeddings, so the MPS run was checked before it started.

## Check

The check scored 5 real prompts from the check stage's scenes: 3 with no remark (typed) and 2 with a spoken L1 appearance remark. Each config was compared with a CPU float32 reference.

| Config | max abs diff in letter log-prob | Same argmax | Min last-token residual cosine (48 layers) |
|---|---|---|---|
| MPS bf16 + eager (used for the local run) | 0.598 | 5/5 | 0.9966 |
| MPS bf16 + sdpa | 0.598 (bit-identical to eager) | 5/5 | 0.9966 |
| CPU bf16 + sdpa (a second bf16 backend, for scale) | 0.674 | 5/5 | 0.9965 |

The gap between MPS and fp32 is the same size as the gap between CPU bf16 and fp32. It is bf16 rounding, not an MPS defect. The Qwen3-VL SDPA bug does not reproduce for Gemma.

The local check stage also passed: letter mass 0.99999, greedy agreement 1.00, accuracy on 20 scenes 0.60, no missing keys, steering hook after/before 1.4e-4. The hearing check on the same 30 scenes gave speech 0.87, against 0.80 on Colab. This is why the Colab run is treated as the official one.

## Files

- `local_validation.json`: per-prompt results for every config
- `validate_numerics.py`: scores the 5 prompts under one device, dtype and attention setting (run from `gs/final_omni` with the run env)
- `compare_numerics.py`: compares each config's saved output with the CPU fp32 reference
- `local_changes.diff`: the only code change for the local run. `omni_model.py` picks MPS when present, and eager attention on MPS.
