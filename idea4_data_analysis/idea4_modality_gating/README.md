# Idea 4: Question-Conditioned Modality Gating (Social-IQ 2.0)

Owner: Anisha Reddy. Report section 8.

We score each Social-IQ 2.0 question under four input conditions (blind, video,
audio, both) with a frozen omni model, then train a small gate that reads the
question text and decides which condition's answer to trust.

## Scripts (run in order)

| Script | What it does |
|---|---|
| `15_fetch_missing.py` | Downloads missing Social-IQ 2.0 clips from YouTube with rate-limit backoff |
| `14_score_qwen_siq2.py` | Scores questions under the four conditions with vLLM (Qwen3-Omni or Nemotron) |
| `14_score_qwen_siq2.sbatch` | Slurm job file for NCSA Delta |
| `16_headroom.py` | Per-condition accuracy, equal averaging, oracle, and breakdown by question type |
| `17_train_gate.py` | Gates trained with the mixture likelihood (L_mix) |
| `18_train_gate_v2.py` | Gates trained with the informative-set loss (L_pick), MiniLM or BGE |
| `19_llm_gate.py` | Zero-shot text-only prior from Qwen3-Omni (does the question need video, audio, or both?) |
| `20_diagnostics.py` | Clip clustering, confidence routing, and LLM-prior checks |
| `21_examples.py` | Picks success and failure cases, with Nemotron agreement |
| `22_gate_forest.py` | Makes Figure 4 (`figures/gate_forest.pdf`) |

## Running

Scoring (one 96 GB GPU, or set `--tp` for more):

```bash
export SIQ2_DIR=/path/to/siq2 MEDIA_ROOT=/path/to/media QWEN_MODEL_DIR=/path/to/Qwen3-Omni-30B-A3B-Instruct
python 14_score_qwen_siq2.py --subset all --tp 1
python 14_score_qwen_siq2.py --subset all --tp 1 --model /path/to/Nemotron-3-Nano-Omni --tag nemotron --no-thinking
```

Analysis (CPU is fine):

```bash
python 16_headroom.py results/qwen_siq2_scores_all.jsonl
python 17_train_gate.py results/qwen_siq2_scores_all.jsonl
python 18_train_gate_v2.py results/qwen_siq2_scores_all.jsonl --loss pick
python 20_diagnostics.py results/qwen_siq2_scores_all.jsonl
python 21_examples.py results/qwen_siq2_scores_all.jsonl --nemotron results/nemotron_siq2_scores_all.jsonl
python 22_gate_forest.py
```

## Setup

- Data: Social-IQ 2.0 train and val splits (620 clips, 3,920 questions). Test answers are not public.
- Models: Qwen3-Omni-30B-A3B-Instruct and Nemotron 3 Nano Omni 30B-A3B (reasoning off), bf16, vLLM.
- Evaluation: 5-fold cross-validation grouped by clip, 3 seeds, paired bootstrap over clips.

Code was written with Claude (Opus 5.5); see Appendix A.1 of the report.
