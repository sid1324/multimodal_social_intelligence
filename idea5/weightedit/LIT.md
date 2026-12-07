# Literature: strong models (or closed-form rules) editing a weaker model's weights

Written 2026-11-25 for the weight-editing sprint (Qwen3-VL-8B-Instruct on EgoNormia). Sources were found by web
search and read in summary form (search snippets or a fetched page), not in full; numbers are as reported by the
authors unless a replication is named. "Replicated?" means independent replication that I could find evidence of.

## 0. The work the request refers to

**Sparks of Weight-Space Programming** (Takehi, Teoh, Zhang, Khattab; MIT CSAIL; blog post, 2 Nov 2026).
https://rikiyat.github.io/blog/weight-space-programming/ ; logs https://github.com/RikiyaT/lm_understand-logs ;
press coverage https://venturebeat.com/technology/like-gene-editing-for-neural-networks-mit-researchers-used-gpt-6-astra-to-edit-qwens-open-weights-directly-boosting-math-performance

- Setup: a frontier LLM (GPT-6 Astra) gets a Python kernel over the target's weights, practice problems from the
  train splits of GSM8K and MATH, and a budget of 10/25/50 forward passes. No gradients or training are allowed.
- Headline: Qwen3.5-0.8B (thinking on), MATH-500 7.9% -> 48.1%, GSM8K 13.8% -> 67.1%, IFEval 21.0% -> 62.3%, after
  subtracting one direction "written by the MLPs of layers 15 and 19" from 64 output columns in each
  (131,072 weights, 0.016% of the model).
- What the edit did: it removed a looping failure. 93.0% of base answers ran into the token limit, 33.1% after the
  edit. The authors say so directly: "Editing weights could remove an obstacle that hid an ability, but it could
  not add an ability the model lacked."
- Negative result in the same post: Gemma 3 270M, which rarely loops (8.5% at the token limit), did not move
  (MATH-500 6.8% -> 7.0-7.7%). With only 10 or 25 forward passes the Qwen loops "barely went away" (12-14%).
- Missing from the post: random-direction control, LoRA/fine-tuning baseline, prompting baseline, confidence
  intervals, seeds. It is a blog post, one LLM, networks up to 0.8B weights. Replicated? Not independently, as far
  as I could find (a Hugging Face demo was rebuilt from the released logs).
- Smaller experiments in the post: writing MinAtar policies from scratch (Breakout 517 vs 25 for PPO-500M, but
  below PPO on Seaquest), fixing a Kinetix controller (0/256 -> 1024/1024 with 3.5% of weights), failing to spot a
  sycophantic Gemma from weights alone (4/4 failures) until given attention patterns.

**Takeaway for this project.** The one large published gain from an LLM-authored edit is a *failure-mode removal*
by *directional ablation* in a few MLP output matrices, found with forward passes on train-split problems. The
EgoNormia analogue of "looping" is over-abstention: Qwen picks "None of these ..." far more often than it is correct
(measured here on train: about 15% of answers vs 2-3% of gold labels). That is the edit most likely to transfer, and
by the authors' own account it would unlock hidden accuracy, not add social reasoning.

## 1. Activation steering, and steering baked into weights

| Work | What was reported | Size of effect | Replicated? |
|---|---|---|---|
| ActAdd, Turner et al. 2023, https://arxiv.org/abs/2308.10248 | Add a difference of activations for a prompt pair at one layer to steer sentiment/topic | Qualitative and perplexity-ratio results on GPT-2-XL | Widely reused |
| CAA, Rimsky et al. 2023, https://arxiv.org/abs/2312.06681 | Mean difference of residual activations over A/B contrast pairs, added at all positions after the prompt | Shifts behaviours (sycophancy, refusal, corrigibility) on Llama-2 chat; reported small effect on MMLU | Yes, but see Tan et al. |
| RepE, Zou et al. 2023, https://arxiv.org/abs/2310.01405 | Reading/control vectors from contrast stimuli (PCA, difference) | Honesty/TruthfulQA gains, behaviour control | Yes (many follow-ups) |
| ITI, Li et al. 2023, https://arxiv.org/abs/2306.03341 | Shift selected attention heads along "truthful" probe directions | TruthfulQA true-rate 32.5% -> 65.1% on Alpaca; multiple-choice accuracy moves only a few points | Partly; gains are metric-dependent |
| Refusal direction, Arditi et al. 2024, https://arxiv.org/abs/2406.11717 | One difference-of-means direction mediates refusal in 13 chat models; removing it from every matrix that writes to the residual stream (rank-1 "weight orthogonalization") disables refusal with little capability loss | Near-complete behaviour change; small benchmark deltas | Yes: reproduced at scale by the open-source "abliteration" community |
| Function / task vectors, Todd et al. 2023 https://arxiv.org/abs/2310.15213 ; Hendel et al. 2023 https://arxiv.org/abs/2310.15916 ; ICV, Liu et al. 2023 https://arxiv.org/abs/2311.06668 | An in-context task can be compressed to a vector and re-injected zero-shot | Recovers much of the few-shot gain on simple tasks | Yes for simple tasks |
| Nullu, Yang et al. CVPR 2025, https://arxiv.org/abs/2412.13817 | VLM weight edit: SVD of truthful-minus-hallucinated features gives a "HalluSpace"; MLP weights are projected onto its null space | Lower object hallucination (CHAIR/POPE) on LLaVA-class models at no inference cost | Follow-ups build on it (https://arxiv.org/abs/2608.09344) |
| Contrastive weight steering, Fierro & Roger 2025 (ICLR 2026), https://arxiv.org/abs/2511.05408 | Direction in *weight* space = difference of two small fine-tunes (behaviour vs opposite), added/subtracted | Controls sycophancy/misalignment, often generalising further than activation steering | Recent; not independently replicated that I found |

Cautions that apply directly here:
- Tan et al., NeurIPS 2024, "Analysing the Generalisation and Reliability of Steering Vectors",
  https://arxiv.org/abs/2407.12404 : steering effects have high per-item variance, sometimes act in the opposite
  direction, and are confounded by "steerability bias" toward particular answer positions or tokens. Earlier
  papers looked better partly because they did not report variance.
- AxBench, Wu et al. 2025, https://arxiv.org/abs/2501.17148 : representation steering (including SAE features)
  trails simple prompting and fine-tuning baselines for concept control.
- None of these papers shows a steering vector *raising accuracy on a reasoning benchmark* by more than a few
  points, except where it removes a specific failure (refusal, looping, hallucinated objects).

## 2. Task arithmetic and model merging

| Work | What was reported | Size of effect | Replicated? |
|---|---|---|---|
| Task arithmetic, Ilharco et al. ICLR 2023, https://arxiv.org/abs/2212.04089 | tau = theta_ft - theta_base can be added, negated, and scaled | Multi-task addition recovers most single-task accuracy on CLIP; negation removes a task | Yes, standard |
| Model soups, Wortsman et al. 2022, https://arxiv.org/abs/2203.05482 | Averaging fine-tunes from one init beats the best single one | +0.5 to +1 pt ImageNet, better OOD | Yes |
| TIES, Yadav et al. NeurIPS 2023, https://arxiv.org/abs/2306.01708 | Trim small entries, elect a sign, merge agreeing entries | +2 to +3 pts over plain task arithmetic in multi-task merges | Yes (mergekit default) |
| DARE, Yu et al. 2023, https://arxiv.org/abs/2311.03099 | Randomly drop 90%+ of a delta and rescale the rest | Little loss per task; helps when merging several | Yes (mergekit) |
| ExPO, Zheng et al. 2024, https://arxiv.org/abs/2404.16792 | Extrapolate past a tuned model: theta + alpha (theta - theta_0), alpha chosen on a dev set | A DPO model trained for 20% of the steps, extrapolated, beats the fully trained one; up to +6.8% on AlpacaEval 2.0 | Code released; limited independent replication |
| Evolutionary merging, Akiba et al. 2024, https://arxiv.org/abs/2403.13187 | Evolution searches merge recipes in weight and data-flow space | Japanese math LLM / VLM that beat their parents | Recipes released; needs many evaluations |

Relevance: the only task-specific deltas on disk are one GRPO "R0" LoRA (norm reward, 40 steps, +2.0 on test, n.s.)
and one "R2" LoRA (spatial prompt). The 90-step R0 adapters that gave +8 exist only as logs. TIES/DARE need several
deltas of the same task to be useful; with one delta the applicable operation is ExPO-style scaling.

## 3. Hypernetworks: prompt- or document-to-weights

| Work | What was reported | Replicated? |
|---|---|---|
| Text-to-LoRA, Charakorn et al. ICML 2025, https://arxiv.org/abs/2506.06105 ; https://github.com/sakanaai/text-to-lora | A hypernetwork emits a LoRA from a task description in one pass; matches task LoRAs on seen tasks and narrows the gap zero-shot | The repo notes results changed when re-run with newer packages |
| Doc-to-LoRA, Sakana 2026, https://sakana.ai/doc-to-lora/ | Same idea for documents | Not found |
| Drag-and-Drop LLMs, Liang et al. NeurIPS 2025, https://arxiv.org/abs/2506.16406 | Prompt batches -> LoRA matrices; "up to 30%" over the strongest training LoRAs on unseen benchmarks | No independent replication found |
| Transformer-squared, Sun et al. 2025, https://arxiv.org/abs/2501.06252 | Per-task singular-value scaling vectors mixed at inference | Not found |
| SEAL, Zweiger et al. 2025, https://arxiv.org/abs/2506.10943 ; self-edit search, https://arxiv.org/abs/2601.14532 | The model writes its own fine-tuning data/directives; updates are still gradient steps | Partly |

Not usable here: every one needs a hypernetwork trained on hundreds of adapters for this exact base model. None
exists for Qwen3-VL-8B, and training one is far outside a few local hours.

## 4. Locate-then-edit (knowledge editing)

| Work | What was reported | Caveats |
|---|---|---|
| ROME, Meng et al. 2022, https://arxiv.org/abs/2202.05262 | Rank-1 update W += Lambda (C^-1 k)^T to one MLP matrix rewrites a fact | Edits single facts |
| MEMIT, Meng et al. 2023, https://arxiv.org/abs/2210.07229 | Least-squares spread over layers, thousands of facts | |
| AlphaEdit, Fang et al. ICLR 2025, https://arxiv.org/abs/2410.02355 | Projects the update onto the null space of preserved keys | Better sequential editing |
| Gupta et al. 2024, https://arxiv.org/abs/2401.07453 ; Gu et al. 2024, https://arxiv.org/abs/2401.04700 | Many sequential edits cause gradual then catastrophic forgetting and harm general abilities | |
| Yang et al. ACL 2025, "The Mirage of Model Editing", https://arxiv.org/abs/2502.11177 | Under realistic QA evaluation, success falls from about 96% to 38.5% | Earlier numbers relied on teacher forcing |

Relevance: these methods insert (subject, relation, object) facts. Social-norm reasoning on unseen videos is not a
set of facts, so the methods do not apply directly. What does carry over is the closed-form machinery: a rank-1
update keyed by an activation statistic and whitened by an activation covariance. I use it to write a constant
steering vector into an existing bias-free matrix.

## 5. What this implies for the sprint

1. Expect a *behavioural* fix, not new competence. The published successes (looping, refusal, hallucinated objects)
   all remove one failure mode. Here that is abstention; under a forced-choice prompt (no "None" option) such an
   edit should show little or no gain. I report that variant to keep the claim honest.
2. Controls are the missing piece in the headline post, so every edit here gets a matched control: a random
   direction with the same norm, layers and scale for steering, and a sign-flipped delta for merging.
3. Methods chosen (all fit in a few local hours):
   - (a) difference-of-means direction for abstention from train items, baked in as a rank-1 edit (ROME-style
     mean key) and, as a variant, removed by weight orthogonalization (Arditi-style);
   - (b) ExPO-style scaling of the one GRPO norm-reward LoRA delta that exists on disk, alpha chosen on dev items
     that adapter never saw;
   - (c) a "correctness" direction (base right vs wrong) as a deliberately sceptical arm, since the literature
     gives little reason to expect it to work.
4. Layer, scale and merge coefficient are chosen on a dev split carved out of train; test is run once on a
   pre-registered list.
