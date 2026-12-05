# Hybrid-path norm SFT: source-readout regularization, not attention-mass redistribution

**Revision date:** 22 October 2026 UTC (21 October evening EDT at initial review). **Version:** FINAL v1.2 — locked dataflow plus bounded transfer-compatibility amendment; planning specification after Astra analysis and three actual Claude Code Opus 5.5/medium plan-only reviews. Final clarifications are dispositioned separately; they were not sent through a fourth review. **Status:** research/implementation specification; full trainer/evaluator not implemented, model not trained or benchmarked, novelty not established. Only the separately identified synthetic parser/index fixtures have run. **Provisional resource:** one H100 80 GB, allocation unverified. **Deadline:** 25 October 2026, 8 PM course-local Eastern time (EDT) = 26 October, 00:00 UTC; PDF itself states 8 PM, with Eastern taken from course context.

This is a substantive redesign of the Qwen3-VL plan for **Qwen/Qwen3.5-9B**. Preserve `norm_sft_experiment_plan_FINAL.md` unchanged as historical specification. This document supersedes its model, adapter scope, attention mechanism, intervention arms, query policy, and associated tests. Appendix A restates the preserved data, split, supervision, evaluation and provenance contracts; this version is self-contained and does not require an unseen historical file. The old Qwen3-VL revision, 36-layer indices, Q/K/V/O count, Transformers v4.57.1 assumption, DeepStack configuration, old softmax-mass controls, and no-empty-thinking-prefix assertion must **not** be carried into the hybrid experiment.

## Locked dataflow

**This is the finalized training/evaluation plan, not an optional direction:** use the small **released NormLens** image–action examples with genuine human judgments for **multimodal SFT**, together with **NormBank text supervision**. The baseline is not mainly NormBank with optional NormLens. Keep the existing custom grouped split and provisional **1,394 train / 297 dev / 291 test** NormLens inputs; final pHash/overlap checks may update counts, but this clarification creates no new split. **NormLens dev selects checkpoints; NormLens test is auxiliary in-domain evaluation. EgoNormia is the final transfer evaluation**, using its native tasks and sensible-set IoU endpoint, with no Ego training, checkpoint selection, prompt/mask tuning or other model selection. Preserve the stated exposure and custom-evaluation limitations. **No unreleased 90K NormLens set, Sherlock or MMSI is part of this plan.** Data-use rights and execution/resource checks are launch gates, not reasons to treat NormLens as optional. Omitting either default training source requires an explicit new decision, not an automatic fallback.

**Execution location and readiness:** this ZIP is a specification, not a runnable training repository. Training is planned for an explicitly authorized GPU host with the provisional one-H100-80-GB allocation; the actual host/allocation, repository checkout, environment, and staged-data/output paths must be recorded in the launch manifest before execution. No GPU host or runnable training command has been established by this document. The existing private data/source audit and these planning files do not launch training.

## 1. Decisions in one page

1. **The concern is real, but layer count is not influence.** Eight full-attention layers can strongly affect later recurrent computation. The erroneous inference is “8/32 layers means only 25% of reasoning can change.” The genuine omissions were restricting adapters to full-attention projections and treating recurrent memory like a softmax probability table.
2. **Adapt native mixer projections in all 32 layers.** Include DeltaNet's native input/read/write/decay/output projections, not only full-attention Q/K/V/O. Add no learned controller or new inference module.
3. **Replace within-visual attention redistribution as the main mechanism.** Use a common source-position readout experiment in both native mixer families. In DeltaNet, a second native recurrence with selected-source values excluded constructs a conditional source-excluded endpoint; it does not manufacture an attention distribution.
4. **Respect native normalization.** Interpolate the native block output with the block output after excluding the selected component. Do not assume scaling a pre-RMSNorm readout yields a proportional perturbation.
5. **Perturb the entire completed-action-to-final-prompt suffix.** Do not condition image-prefix writes or early action rows on later action text. Use one intervention site per perturbed forward, with a depth-matched schedule spanning both families; do not corrupt 32 layers simultaneously.
6. **Keep genuine SFT.** Half clean and half internally perturbed NormLens label CE; identical NormBank supervision across arms; no evidence targets, teacher-label loss, rationale targets, RL, or synthetic norm labels. Native inference has no selector, tagged state, interpolation, or extra kernel.
7. **Split the ambition.** Midterm priority: B0/B0-cal/B1, permitted tiny-tensor algebra tests, visual/normative error analysis, and this updated mechanism. None of those model/test results is claimed completed by this planning document. Optional intervention pilot comes afterward. Paper priority: architecture-specific comparisons, matched-strength controls, multiple seeds, and stronger social-context evidence. The present split cannot support a strong contextual-norm-learning claim.
8. **No guarantee of publishability.** The contribution candidate is a controlled study of normative judgment and source-readout regularization in hybrid VLMs, not discovery of dropout, attention grounding, recurrent gates, or hybrid visual memory.

## 2. Research question and claim hierarchy

**Paper-level question:** Under a fixed supervised training budget and fixed **nominal** one-site intervention dose, does regularizing visual-source readouts in a hybrid VLM improve native normative judgment, and does allocating that budget to recurrent layers, full-attention layers, or a mixture change the outcome? Does any gain concern social acceptability rather than only physical impossibility, format learning, or language priors?

Three linked, falsifiable questions:

- **RQ1 — outcome:** does ordinary SFT improve held-out human-vote prediction over the frozen model, and which part is Wrong/Okay versus Impossible?
- **RQ2 — hybrid mechanism:** does targeted source-readout regularization beat clean SFT and same-support-size random regularization? Under one-site-per-forward budgets, how do full-attention-only, Delta-only, and balanced mixed-family schedules compare?
- **RQ3 — adverse alternative:** does suppression instead teach the model to disregard images, compensate through other pathways, or amplify textual priors? Better clean accuracy alone does not settle this.

The fixed-nominal-budget mixed-family comparison is **not** an additive factorial experiment: it divides a fixed exposure budget between families. It cannot establish the incremental effect of adding Delta perturbations while keeping full-attention perturbation dose unchanged, or a synergy of simultaneous knockouts. Such a factorial is a later separately specified experiment, not a hidden interpretation of the mixture. Moreover, equal site counts and η do not equalize output displacements across families/depths. RQ2 estimates performance under these explicitly different nominal schedules; it cannot establish intrinsic architectural superiority at matched effective perturbation strength. Report per-family/per-block effect distributions beside every route comparison; a matched-strength family experiment would require its own preregistered protocol.

**Positive hypothesis (not an assumption about the data):** where multiple useful visual cues exist, occasionally weakening a frozen model's dominant source-position readout may reduce brittle reliance on that route while clean supervised examples retain the original task. The predicted pattern is lower native vote NLL on the fixed unique-modal Wrong/Okay subset, with a larger clean-image improvement than text-only improvement. Define descriptive image advantage on that subset as `D(model)=NLL_vote(shuffled image)−NLL_vote(correct image)` using original targets; the proposed pattern is `D(H-T)≥D(B1)`, not a reduction in image dependence. Report changes in P(Impossible) beside D because the mismatch itself can alter feasibility. These are dependence diagnostics, not valid counterfactual judgments; an Impossible-driven shift cannot establish the hypothesized social mechanism. These are prespecified secondary/descriptive signatures, not co-primary endpoints or proof of grounding; if alternate evidence does not exist, the mechanism may instead teach damaging invariance. No native attention/component decrease is predicted as a necessary success condition.

**Current evidence ceiling:** NormLens has 1,982 distinct image–action inputs, 1,742 images, and human judgment votes. The completed provisional exact-RGB split audit found **zero test same-action/opposite Wrong–Okay context pairs and four prior-breaking examples**. There are no provided person-role, affected-party, evidence-region, or safe-to-remove annotations. Current context diagnostics remain descriptive. No “learned normative context,” “found the morally relevant person,” or causal evidence-localization claim is supported by a mask or this dataset structure alone.

## 3. Verified backbone facts and the actual paths

The inspected [official 9B config](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/config.json) has 32 decoder layers, with full attention at zero-based **3, 7, 11, 15, 19, 23, 27, 31** and GatedDeltaNet at the other 24. Hidden size is 4096. Full attention uses 16 query and 4 KV heads of dimension 256; DeltaNet uses 16 key and 32 value heads of dimension 128, and a causal convolution of width 4. No DeepStack indices are listed. These inspected moving-branch facts are not immutable execution pins.

The [official Transformers implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py) applies a native sigmoid output gate in full attention and gated RMS normalization in DeltaNet. Its recurrent path includes causal convolution, Q/K normalization, decay, corrective writes, and an output projection. The plan preserves those operations rather than replacing the model with a textbook linear-attention approximation.

**First-principles interpretation:** with image tokens before action text, image-prefix representations cannot natively depend on later action words. Image tokens write into recurrent state; later tokens retain, overwrite, or read that state. Full-attention layers can retrieve image-position values and write image information into text-position residuals. Later recurrent layers therefore receive visual information both directly at image positions and indirectly through text representations. The residual stream, MLPs, convolution, and the other layers also carry information. A low direct visual-position contribution is not proof that a model ignored its image. [TimeViper](https://arxiv.org/html/2511.16595v1) provides relevant prior evidence of vision-to-text aggregation in a different hybrid VLM; it is motivation to measure this possibility, not proof about this checkpoint.

Consequently:

- Full-attention-only perturbations are a valid restricted experimental arm, not intrinsically ineffective.
- All-32-layer adaptation fixes the parameter-coverage omission but does not prove all pathways are behaviorally used.
- Explicit recurrent interventions test something the old softmax hook did not touch directly.
- No finite set of local interventions eliminates every bypass or gives a percentage of total visual reasoning.

## 4. DeltaNet derivation: write, retention, and read are different

Use one head, with state orientation `S_t ∈ R^(d_k × d_v)`, normalized key `k_t`, scaled normalized query `q_t`, value `v_t`, decay `α_t = exp(g_t)`, and update strength `β_t`. The [Gated DeltaNet recurrence](https://arxiv.org/abs/2412.06464) in this orientation is:

```text
Sbar_t = α_t S_(t−1)
S_t    = Sbar_t + β_t k_t [v_t − Sbar_tᵀ k_t]ᵀ
       = A_t S_(t−1) + β_t k_t v_tᵀ
A_t    = α_t (I − β_t k_t k_tᵀ)
y_t    = q_tᵀ S_t
```

`β_t` simultaneously controls the new value term and removal of an existing association. Reducing β is **not** simply “drop this visual token's write”: it also changes retention of earlier content. Changing decay α changes all previous memory carried through that step. Applying softmax to `q·k`, or renormalizing β across visual positions, implements a different mechanism and has no native attention-mass interpretation.

### 4.1 Derived source decomposition — local, conditional, not semantic attribution

Let `m_j` be a frozen binary membership mask over selected image-token **source positions**. For the current layer's unchanged live `q,k,g,β`, construct:

```text
C_0 = 0
C_t = A_t C_(t−1) + m_t β_t k_t v_tᵀ
yS_t = q_tᵀ C_t
```

Then, writing `K` for the native recurrent operator before its output normalization,

```text
y  = K(q,k,v,g,β)
yS = K(q,k,m·v,g,β)
y − yS = K(q,k,(1−m)·v,g,β)          [zero initial state]
```

This is a derived linear decomposition in **v conditional on the layer inputs/coefficient tensors**. It neither linearizes the whole network nor assumes coefficients are constants for backpropagation. During training, gradients flow through both calls and all shared live tensors. Only the reference mask is frozen.

For intuition, expanding the recurrence gives a contribution from source j at query t proportional to `β_j q_tᵀ(A_t … A_(j+1))k_j · v_j`. The intervening product includes retention and later erasure, so raw current `q_t·k_j` is not its effective weight. Coefficients can be signed and are not a probability distribution. Conservation of total visual probability mass is therefore the wrong contract.

**Meaning of “source”:** a selected post-convolution value at an image-token index is already contextualized and can include nearby positions. Visual information may also be written from unselected image or subsequent text positions. `C` is the component injected at selected source positions in this one conditional recurrence, **not all information originating in those pixels**. Do not label it ground-truth action-object evidence, moral evidence, or faithful causal attribution.

**State scope:** the auxiliary recurrence does not replace the native state of the intervened layer. Later layers may nevertheless change their states because their text inputs changed. “Memory is untouched everywhere” would be false.

### 4.2 Why the tempting alternatives are not defaults

| Alternative | What it actually changes | Decision |
|---|---|---|
| Scale β on image positions | New writes and erasure of previous memory | Reject as the claimed source-removal operator; only a separate retention experiment. |
| Change α or erase state at image/text boundary | Retention of a broad, mixed memory | Reject as an action-specific evidence perturbation. |
| Softmax Delta QK and redistribute its mass | Replaces native recurrence with another computation | Reject. |
| Scale post-convolution selected v with one kernel | Clean conditional source attenuation, but changes outputs at image/earlier positions too | Separate experiment requiring a new registration; not an automatic fallback. |
| Multiply selected readout component before RMSNorm | Nonlinear, example-dependent dose; near-cancellation only when the removed component is nearly collinear with the whole readout | Do not use as the default dose definition. |
| Add permanent context/attention gate or new memory | Architecture and inference change | Outside this native-inference plan. |
| Perturb all 32 layers simultaneously | Large compounded corruption, weak route interpretability | Reject for bounded pilot. |

The one-kernel value alternative is not intrinsically invalid. However, using a whole-action-derived mask at image-prefix writes makes those training prefix states depend on future action text. That is not label leakage, but is a train-only noncausal augmentation and a distinct hypothesis. If used at all, label this explicitly, do not claim prefix consistency, and do not silently substitute it for the main operator when deadlines approach. **Default fallback on implementation failure is clean B0/B1, not an untested replacement.**

## 5. The revised operator: source-readout endpoint regularization (SRER, working name)

The working name is descriptive, not a novelty claim.

For each selected layer, let `y` be its native pre-output-transform readout and `yS` its selected-source component. Define `F_l` to be that layer's exact native post-readout processing with the same live output-gate values:

- Full attention: native output gate and output projection.
- DeltaNet: native gated RMS normalization, reshape, and output projection. In the inspected source, per value head `norm(y,z)=w·[y/sqrt(mean(y²)+epsilon)]·SiLU(z)`, **normalization before gating**, not a sigmoid gate or normalization after the product. The RMS is computed in FP32; normalized y is cast to input dtype for multiplication by w; the gate is `SiLU(z.float())`; the product is cast back to input dtype before reshape/out_proj. Preserve the exact source dtype order and native epsilon rather than algebraically reordering it. Full attention instead uses a sigmoid output gate. Native Delta coefficients are `beta=sigmoid(b)` and `g=−exp(A_log.float())·softplus(a.float()+dt_bias)`, with `alpha=exp(g)`; these live values are shared by both scans.

At eligible post-action rows R only:

```text
o_clean = F_l(y)
o_excl  = F_l(y − yS)
o_train = o_clean + η (o_excl − o_clean)      η = 0.25
```

Other rows use `o_clean` exactly. Add the usual residual and execute the normal MLP afterward. Preset rationale: k=25% targets a minority of image source positions, η=.25 retains a 75% native endpoint contribution, and one-site/half-clean training limits compounded corruption. These are conservative heuristic choices, not optimized values, proven label-preserving doses or a power calculation. For implementation, compute the source-excluded endpoint directly as `y_excl=K(q,k,(1−m)·v,g,β)` rather than subtracting two BF16 readouts. This avoids cancellation error; `yS=K(m·v)` remains the mathematical/test/optional diagnostic component. Interpolate output endpoints in FP32 and cast back to the native block-output dtype; η=0/disabled must literally bypass the custom path. The excluded endpoint is not an input-image crop and is never assigned a separate new annotation; the final training forward still receives ordinary human vote CE.

For full attention, conditional on its native weights/gate, `yS_t = sum_(j in S) a_tj v_j`. Because its post-readout transform is linear in y, the interpolation equals partial selected-source attenuation there. For DeltaNet, RMS normalization is nonlinear, so **do not claim exact fractional source subtraction after normalization**. Endpoint interpolation gives a precisely scaled *block-output displacement* instead: `||o_train−o_clean|| = η ||o_excl−o_clean||` for the chosen norm and fixed endpoints.

The rationale is a controlled post-transform dose, not a claim that RMSNorm generally cancels source subtraction. Near-cancellation is a special case when the selected component is nearly collinear with the total readout; ordinarily subtraction changes direction as well as scale. Mixing two normalized/gated endpoints also changes magnitude: unlike a single normalized readout it need not lie on that transform's output manifold. Log pre-gate normalized endpoint and mixture RMS, post-gate RMS, and final projected endpoint/mixture norms per family/block. This magnitude effect is another confound in family comparisons. The construction does not guarantee a nonzero endpoint difference: measure it. At every probed Delta head, log `||y_excl||/max(||y||,1e−8)` and excluded-readout RMS. Flag ratio<1e−3 and excluded RMS≤sqrt(native epsilon) as low-signal endpoints. **Policy: retain the exact native normalization and endpoint, with no head dropping, clipping or replacement by clean values.** Near-zero endpoints can normalize numerical/small residual signals; these flags quantify the risk, not a new learned or silent adaptive gate. Nonfinite computation remains a hard stop. Signed contributions can also cancel, making exclusion increase an output norm. “Suppression” describes source exclusion before the native transform, not a monotonic reduction in every feature, final probability, or information quantity.

**What is not preserved:** visual probability mass, output norm, semantic information, downstream importance, or full-network causal attribution. **What is preserved:** original input tokens, ordinary architecture/weights except LoRA, native within-layer coefficient computations, all unselected output rows, and a fully native no-hook inference path.

### 5.1 Exact causal rows

`R = all nonpadding positions from the last token overlapping the complete ACTION span through the final prompt token, inclusive`. The final prompt token is identified **after** the checkpoint's full native generation prefix, including the closed thinking block. All rows are input-only, follow the image and have the whole action available. This includes the instruction/category-definition suffix and template rows, preventing the obvious unperturbed-suffix readout bypass at the chosen layer. It does not remove the residual stream, earlier action-row information, other layers or semantic information already mixed into text.

The source selector remains the completed-action row; the same frozen action-derived support is applied across the whole suffix, not recomputed from each row or future answer text. This selector/readout-row mismatch is deliberate and tested, not a claim of row-optimal relevance. A final-prompt selector would be a separate future ablation. Do not apply a full-action-conditioned mask to early action rows or image-prefix outputs. Use synthetic changes to the later category/instruction suffix, first asserting identical token IDs through the completed-action row, and unit-test that all earlier hidden states/reference scores are unchanged; changing the action may affect the completed-action-to-final-prompt suffix rows, as intended.

### 5.2 Fixed support selector

For a modest, reproducible first experiment, retain a **frozen full-attention affinity proxy**, not a learned evidence classifier:

- Base model before any SFT, same fully serialized prompt/image, no gold answer, caption, rationale, or source metadata.
- Reference **full-attention layer 19**, all 16 query heads, completed-action row only. This is also the full-attention site in block4: report that block separately in reach/manipulation/displacement and route-allocation analyses. Do not silently exclude it or pretend that selector self-alignment is absent. Highest attention mass does not guarantee highest signed value/output influence.
- Average native attention probabilities over those heads; rank **actual processed image-placeholder/patch positions** only, confirmed by image-token ID and the processor grid. Exclude vision-start/end, video, padding, system and ordinary text tokens. Do not treat visual boundary tokens as patches.
- Select `k=max(1,min(n−1,ceil(.25 n)))`, deterministic token-index tie break.
- Fixed mask across epochs; source indices stored relative to the processed visual-token list with model/processor/prompt/grid hashes.
- Random control uses a fixed per-example support of the same k: SHA256 of compact UTF-8 JSON `["random_support_v1",20261022,example_id]` with separators=(",",":"), ensure_ascii=False; interpret the first 64 bits unsigned big-endian as the NumPy PCG64 seed. Use `np.random.Generator(np.random.PCG64(seed)).permutation(n)[:k]`, then sort the selected relative indices ascending. Cache indices/version. This independent fixed support seed is shared across optimization seeds, so their variance does not additionally mix resampled support variation. Never use Python hash or refresh support per epoch.

For fewer than two image tokens, invalid grid/span alignment, nonfinite scores or an empty action: mark unsupported and leave the example clean in all compared perturbation arms. Systematic alignment failure is a stop, not a fallback. Report coverage and source-position inclusion rates, especially the first two actual image patches. Also log attention to BOS/vision-boundary/sink-adjacent positions as diagnostics (they remain ineligible patch-source selections). Log native output-gate means per reference head and their association with attention scores: the selector intentionally ignores gate/value magnitudes and may prioritize a gated-off head or an attention sink. A gate-weighted/native-Delta selector would be a separately registered ablation, not an unreported correction.

Why keep one common support across families? It holds the selected source positions fixed while changing the computational route. It does **not** assert that a full-attention-selected set is optimal or equally influential in DeltaNet. If it has negligible recurrent effect, that is a limit of this selector/mechanism combination, not evidence that recurrent pathways never matter. A Delta-native source-ranking extension is a later separate ablation; it is not needed to manufacture a result before midterm.

The exact generic selector intentionally uses the same action-judgment system framing/image/grid and user text `Describe what is visible in this image.`, with native nonthinking generation prefix, reference full-attention layer 19/all 16 heads, and the last token overlapping that complete generic-query text. Select the same top 25% of actual image positions with the same tie rule; cache once per image. No category definitions or labels are added. This is a generic **query** under matched task framing, not a fully action-neutral prompt; changing to a neutral system is a separately specified control.

Frozen dev diagnostics: support overlap with that generic image-query selector, overlap between different actions on the same image, random-support overlap, and mask/potency coverage by class after the mechanism is frozen. Generic-query overlap is a warning about action specificity, not a threshold that certifies evidence quality. The no-label potency screen may use all eligible dev inputs; labels are excluded from its decision rule. High action/generic Jaccard (>0.7 median, predeclared warning) blocks a strong action-specific interpretation absent a later generic-saliency control.

### 5.3 One-site, depth-matched schedule spanning the hybrid stack

All SFT arms adapt all 32 layers. In each **perturbed** NormLens microbatch, select one site; clean/NormBank forwards select none. Use a saved deterministic schedule independent of labels and outcomes:

1. Choose one of the eight four-layer blocks uniformly.
2. Full-attention-only condition uses layer `4b+3`.
3. Delta-only condition uses one of `4b,4b+1,4b+2` uniformly.
4. Hybrid condition allocates half its perturbed forwards to each family, with the same block/depth distribution and uniform Delta offsets.

Implement base entries `[(b,d,f) for b in range(8) for d in range(3) for f in ["FA","D"]]`. Seed PCG64 with the first64 SHA256 bits of compact UTF-8 JSON `["intervention_schedule_v1",20261022,0]`, unsigned big-endian (separators=(",",":"), ensure_ascii=False). One persistent `Generator(PCG64(seed))` emits `permutation(48)` for each successive cycle; concatenate permuted entries, do not reset at epoch boundaries, and truncate only the final partial cycle. Store the actual sequence. This schedule is shared across optimization seeds; data ordering/adapter initialization still vary with those seeds. Thus every Delta layer is selected once and every full-attention layer three times per completed hybrid cycle. This explicitly allocates **equal family**, not equal individual-layer, exposure. The schedule is indexed by actual NormLens microbatch ordinal and immutable through backward/recomputation/resume. For family-only controls, reuse exactly the same number of intended perturbed slots and same block/offset sequence and force its family. Unsupported examples still consume a slot; because their perturbed result equals clean, skip its duplicate forward and use full-weight clean CE, not half-weight CE. Log skips and supported/nominal site counts. For 1,394 examples, one epoch is29 complete cycles+2 entries; three epochs are87 complete cycles+6 entries. No balancing by label, resampling or discarded remainder. Log counts by site, example, and family; do not imply every example experienced every layer.

A fixed adjacent Delta18/full19 fixture is an engineering test, not the scientific training distribution. Hybrid here means a stochastic mixture across training examples/steps, **not simultaneous removal of both routes on an individual forward**.

## 6. Native adapter and serializer contract

### 6.1 Adapter scope and count

Freeze ViT, visual merger, MLPs, embeddings, LM head, native convolution/norm parameters, `A_log`, and `dt_bias`. Use rank16/alpha32/dropout0/bias-none LoRA on these text-decoder modules only:

```text
Full attention (8 layers): self_attn.{q_proj,k_proj,v_proj,o_proj}
DeltaNet (24 layers): linear_attn.{in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,out_proj}
```

The names are the inspected implementation's names; **split projections as listed are a hard architectural/source-pin requirement**. Enumerate actual modules before wrapping and assert they are text decoder modules. A fused `in_proj_qkvz`/`in_proj_ba` implementation changes shared LoRA factors and adapter capacity, not just names/counts: stop and create a newly specified common adapter condition if a fused implementation is selected; do not explain away the mismatch after a run. Native gate projections receive LoRA, but **no new learned gate is added**. Excluding native gate projections would be a different adapter-capacity condition, not an automatic simplification for the proposed arm only.

Arithmetic from inspected dimensions gives expected trainable LoRA parameters:

- Full attention: 491,520/layer × 8 = 3,932,160. `q_proj` also emits the native output gate; it is not a 4096→4096 matrix here.
- DeltaNet: 590,848/layer × 24 = 14,180,352.
- **Total: 18,112,512**, subject to verification against the pinned implementation and actual named-module inventory. Stop on unexplained mismatch. This is a derived expectation, not a loaded-model measurement.

Every main arm has exactly this capacity and the same initialized adapters for a given seed. A frozen Delta-parameter baseline is optional post-midterm and cannot replace the matched clean SFT comparison.

### 6.2 Model/runtime and chat-template migration

Use the ordinary `Qwen3_5ForConditionalGeneration` architecture with safetensors and no remote model code. Record immutable model, processor, chat-template and Transformers commits, all installed package/kernel versions, and backend-dispatch inventory **before execution**. Moving `main` URLs establish this design inspection only; they are not launch pins. Do not reuse the Qwen3-VL v4.57.1 environment assertion.

The [current official template](https://huggingface.co/Qwen/Qwen3.5-9B/blob/main/chat_template.jinja) emits an empty closed thinking block when `enable_thinking=False`. Therefore deliberately set that flag for direct-answer SFT and evaluation, retain the native template's closed block, and score A/B/C or D/E/F immediately afterward. The old requirement “template must contain no empty think block” is removed. Verify exact prompt-prefix equality and one-token answers with the actual processor; do not manually strip template tokens or confuse template content with generated reasoning targets.

Use Appendix A's exact NormLens and NormBank prompt text, native label mappings, image-first order, full-vocabulary FP32 vote CE, task-specific answer IDs, last-nonpadding indexing, no gold answer in input, no sequence packing, and no truncation. Retain the initial 1,024-token/64–256-visual-token budgets but assert real processed dimensions with this processor. Train `use_cache=False`; no reused native or auxiliary state across examples. Reference model is eval/no-grad; trainable decoder execution must retain autograd.

## 7. Objectives and staged experiment matrix

Let `CE_N` be original per-record human-vote next-token CE and `CE_T` the genuine NormBank target CE.

```text
B1: L = mean CE_N(clean) + 0.25 mean CE_T
H-T/H-R/F-T/D-T: L = 0.5 mean CE_N(clean)
                     + 0.5 mean CE_N(perturbed) + 0.25 mean CE_T
```

Same inputs and vote targets across the two NormLens forwards; sequential weighted backward and one optimizer step. Their gradients sum through shared parameters; there is no cross-branch teacher, stop-gradient consistency, or distillation objective. This is supervised internal-path regularization, not consistency training. With dropout zero, B1 is exactly the η=0 objective: two identical half-weight clean CE passes have the same gradient as one clean CE pass; verify once and do not spend a second baseline forward in every update. The clean branch reduces pressure to solve a permanently damaged task but does **not** prove essential evidence remains available or prevent language shortcuts.

| Arm | Role | Midterm priority |
|---|---|---|
| B0 | Frozen Qwen3.5-9B native judgment | Required if authorized/use-cleared |
| B0-cal | Bias-only dev calibration of frozen conditional label probabilities; no extra forwards | Required cheap comparator for Stage 1 conditional NLL |
| B1 | Clean SFT, all-family native mixer LoRA | Required next |
| H-T | Hybrid scheduled targeted SRER | Optional bounded pilot |
| H-R | Same hybrid schedule, same-size fixed random support, same η | Required alongside H-T before targeted-vs-random comparison |
| F-T | Full-attention-only schedule, same common support/operator | Paper route-allocation ablation |
| D-T | Delta-only schedule, same common support/operator | Paper route-allocation ablation |
| H-Rmatch | Random support with post-block effect matching | Paper strength/specificity control |
| Generic support / data ablation / second backbone | Test selector/data/generalization claims | Later, separately budgeted |

**Minimum midterm is B0 and its no-extra-forward B0-cal diagnostic, B1, visual/normative error analysis and the updated proposal.** H-T without H-R is a feasibility run, not targeted-regularization evidence. F-T/D-T are not blockers for that minimum and do not become four distinct team baselines merely by appearing as rows.

The direct nonthinking B0 is the controlled comparator for this direct-answer SFT, not asserted the checkpoint's strongest possible inference setting. For NormLens, thinking-mode and answer-letter permutation diagnostics remain deferred. The separately preregistered Ego sensible-task position/format diagnostics in A5.1 are included in v1.2; they do not alter this NormLens comparator. Parsed thinking-mode accuracy would not be comparable next-token vote NLL and could not tune the direct protocol.

Native gate health: on the fixed first 32 dev examples by the potency hash, record per-Delta-layer g and β quantiles (1%,50%,99%), means, and fractions of β<1e−3 or β>1−1e−3 at base and each native dev checkpoint evaluation. Separate image positions and post-action text suffix where feasible. These are health diagnostics, not label-based selection criteria; nonfinite values stop the path, but finite drift does not trigger arm-specific learning-rate/gate edits.

Core defaults: AdamW lr 1e−4, betas(.9,.999), eps 1e−8, wd.01, grad clip 1, warmup 5% then cosine; effective NormLens batch 16, one NormBank record per NormLens record; microbatch 1 initially; seed 17 pilot and seeds 17/29/43 paper; select one or three epochs from measured resource budget before any main run, identical horizon/candidate checkpoints across arms. Use three only if measured complete-update times for all selected core arms, planned evaluation/cache/IO, and 25% contingency fit the verified allocation and reporting cutoff; otherwise one for all. If even one does not fit, drop the optional pilot rather than train mismatched horizons. These are preregistered starting choices, not established optima for this model. All main runs start from the same base, never a partly trained B1. Preserve base BF16 weights and FP32 trainable LoRA/optimizer state; save unmerged adapter tensors in their actual FP32 training dtype without downcasting. Fresh reload must preserve every adapter tensor dtype/value before inference comparisons; never blame intentional BF16 export quantization for an identity-test failure.

Rights contingency is fully specified here: no affected-data run while applicable use basis is unresolved. Joint NormBank+NormLens is default. A user-approved NormLens-only rights contingency must precede Seal A and be common to every arm. It is not silently chosen because joint work is inconvenient.

## 8. Implementation feasibility, gradients, and costs

### 8.1 No custom recurrent backward as the default

At the selected Delta layer, obtain live post-convolution q/k/v and g/β once. Call the same pinned native recurrent/chunk operator twice with identical q/k/g/β and zero initial state, once with v and once with `(1−m)·v`, the source-excluded values. Compute `K(m·v)` only for the small decomposition tests/optional diagnostics, not as a third scientific-training call. Do not recompute convolution on a masked input: masking before convolution changes q/k and neighboring source terms. Apply Q/K normalization, repetition, and scaling exactly once in the native locations. Auxiliary final-state output is unused; no cache mutation is permitted. Native and auxiliary calls must use the same FP32 recurrent-state/accumulation contract with BF16 inputs/outputs on H100, as verified in the pinned operator. Do not silently cast the auxiliary state to BF16 or substitute a different precision kernel.

At the immutable source pin, inspect the complete mixer-readout→residual-add chain. F must include **every** native operation in that interval; a newly introduced post-mixer/sandwich norm changes F and requires tests/specification, not omission. Reuse the same native post-readout transform for `F(y)` and direct `F(y_excl)`. Gate z comes from the same current input and is not recomputed from the excluded endpoint. At the selected full-attention layer, compute the source-excluded readout directly with the same native attention weights and `(1−m)·v`; eager implementation is the correctness reference. Selected-source yS is available for tests, but training need not subtract it. The production optimization candidate is a second SDPA call restricted to the post-action suffix query rows R and masked values, with the original all-key normalization and explicit per-row causal/padding mask. Even though R is a contiguous suffix here, do **not** assume a shortened query tensor receives the correct offset from `is_causal=True`; pass the sliced native causal/padding mask and `is_causal=False`. Reuse the native already-normalized, post-RoPE q/k and native v tensors, slicing only query rows/mask. Never recompute one-dimensional RoPE positions for the suffix: native multimodal position IDs must remain intact. Verify GQA repetition, exact multimodal RoPE/scaling, gates, outputs and gradients against eager. This is an optional backend version, not a prerequisite for baseline or an assumed compatible fast path. Attention dropout is zero, so no inconsistent dropout draws may enter the two calls.

The selected module must call the intended kernel implementation. A module-level fused/kernelized replacement might bypass a Python hook entirely. Log active dispatch and assert with a deliberate synthetic mask that the intended **block output** changes. Correctness/default scientific policy is explicit eager full attention at all eight text FA layers, with the same pinned native Delta chunk backend in all arms. Mask cache extraction and clean evaluation use that same policy. An all-SDPA or mixed selector-eager implementation is a later shared backend condition only after parity tests; never silently mix reference/arm backends. Set a consistent backend policy across compared arms; use the same wrapper with literal native delegation when disabled.

### 8.2 Gradient contract

- Differentiate both endpoints and both native kernel calls through shared q,k,v,g,β,z and the native projections/LoRA. The decomposition is conditional algebra, **not a detached-coefficient surrogate**.
- Freeze only the reference model/mask, schedule, and constant η. No detach of the source-excluded endpoint (or yS in decomposition fixtures), no auxiliary teacher CE, no gradient through top-k selection.
- Do not store detached tagged states from one optimizer step and reuse them at another. Compute them from that forward's current layer tensors.
- Non-reentrant checkpointing requires immutable per-forward metadata held through its backward/recomputation. Sequential clean/perturbed backwards must not flip a global flag while an earlier graph is pending.
- One optimizer/scheduler update after accumulated weighted losses; common clipping/precision rules. Frozen original weights must remain unchanged. Keep the ViT and merger eval/frozen under `torch.no_grad()` (nothing upstream is trainable); explicitly pin their attention backend to eager as well, verify dispatch, and use it identically across arms/reference/native evaluations. Downstream trainable decoder execution retains autograd.

### 8.3 Resource accounting

This does **not** add a full second model copy or auxiliary states for all 24 layers on every forward. Only the selected Delta layer has an extra scan in the perturbed pass. Its state per example is `32×128×128` FP32 elements, about **2 MiB**; a full 1,024-position BF16 readout is about **8 MiB**. Those are tensor-size calculations, not peak training-memory estimates: chunk intermediates, autograd, endpoint operations, base-model activations and checkpoint recomputation dominate differently.

The clean/perturbed objective already requires two NormLens forwards/backwards versus B1's one. The auxiliary scan/projections add further cost. A Python per-token recurrent loop is a correctness oracle on tiny tensors, not a presumed viable 9B trainer. Test the native fused/chunk implementation's backward for the two-call construction. If native kernels are unavailable or fail equivalence, evaluate whether the pinned PyTorch chunk fallback fits the allocation; do not assert “one H100 is enough” without measurement. No kernel installation, model download, GPU run, or repository edit is authorized by this document.

After authorization: tiny synthetic tests → allowed-data smoke → measured complete-update throughput/memory → freeze feasible horizon for all core arms. Include reference-mask caching, dev scans, native evaluation, IO and 25% contingency. If baseline itself does not fit, pause for an explicit resource/config decision. If only the custom mechanism fails or is too slow, finish B0/B1 and report SRER as proposed. Do not let an intricate method prevent the midterm's baseline results.

## 9. Acceptance tests and stop gates

**A. Model and serializer**

1. Assert architecture/layer indices/module counts, LoRA count, frozen-weight inventory, exact prompt/image/action alignment, real visual-token counts and no gold leakage.
2. Batch-1 evaluation is the default. If batching/right- or left-padding is introduced, batched logits/generation must match each unpadded batch-1 fixture under the declared tolerance; test padding attention and recurrence masks explicitly. If it fails, retain batch-1 rather than reporting padded-batch metrics. Check the closed nonthinking generation prefix and one-token target boundary for all six response letters. If invalid, stop and specify tested multi-token CE; never guess token IDs.
3. Native wrapper-disabled forwards must literally delegate to native operations. Record deterministic-kernel availability and ten repeated untouched/disabled forwards. Require bitwise equality when untouched repeats are bitwise stable; otherwise compare against the measured native repeat floor under the explicit export/fixture limits below, not a claim of exact determinism. Audit kernel dispatch. Baseline tests do not require any intervention.

**B. Source algebra on tiny synthetic tensors**

4. Numeric acceptance thresholds are engineering checks, not accuracy guarantees: on tiny FP32 fixtures use output/state atol=2e−5, rtol=2e−4 and gradient atol=5e−5, rtol=5e−4 against an independent reference. A float64 algebra oracle uses finite-difference ε=1e−5 with atol=1e−5, rtol=1e−3. BF16 native-versus-reference tests require output atol/rtol≤0.02, gradient atol/rtol≤0.05, plus normalized RMS output error≤0.02 and gradient error≤0.05 (denominator max(reference RMS,1e−8)); include actual-scale and small-magnitude fixtures. Wrapper-disabled mathematical delegation is mandatory. Numerical equality is exact when native repeats are deterministic, otherwise bounded by the measured native-repeat floor; cross-kernel BF16 tolerances are not a substitute for that stricter identity comparison. Checkpointing on/off, eta=0 gradient equivalence and sequential/summed backward use these declared dtype-specific gradient tolerances plus reported repeated-native gradient variability. If atomic backward prevents bitwise equality, record that limitation rather than promising exact resume. Stop/diagnose failures; any tolerance revision is documented before Seal B, never relaxed to hide a failed result.
5. `K(v) ≈ K(mv)+K((1−m)v)` for random masks, actual normalized/repeated head shapes and zero initial state. All-zero/all-one masks, padding, short sequences, nonuniform β/α and signed values are included. Equalities are numerical, not bitwise promises across separate kernels.
6. η=0 bypass is exactly native. Empty support bypass is native. Endpoint interpolation displacement scales linearly with η. No per-row probability/mass conservation assertion is made for SRER.
7. Only R changes at the selected block; all layers below the site and all pre-R rows at every layer must match clean execution under native-repeat numerical tolerances (bitwise only when native repeats are deterministic). No prefix-state reuse optimization is included in this version; a later cached-prefix trainer would need its own gradient/cache tests. Use synthetic future-category/instruction variants whose token prefix through the completed action is first verified identical; completed-action reference scores and earlier outputs must be numerically unchanged under the native-repeat tolerance.
8. Finite-difference/autograd fixture checks through both scans and nonlinear endpoints. Compare against a deliberately detached source-excluded endpoint to ensure that wrong implementation fails the test.
9. Gradient checkpointing on/off and sequential/summed-backward equivalence; saved schedule and mask survive recomputation and same-environment resume with exact saved data/site/RNG/optimizer metadata (not promised bitwise weight identity under nondeterministic kernels).

**C. Frozen dev-only engineering potency gate**

10. Run on the **frozen base before any SFT**, using the first `min(128,N_eligible_dev)` input-only records sorted by SHA256(`"hybrid_potency20261022|"+example_id`); require at least 64 eligible records or defer this method screen. Each selected input receives one FA and one Delta intervention at the same block, with block/Delta-offset assigned by base entries `[(b,d) for b in range(8) for d in range(3)]` and successive `permutation(24)` calls from PCG64 seeded via SHA64 of compact JSON `["potency_schedule_v1",20261022,0]`, with the same byte construction as above. Truncate the last cycle, share assignments across arms/checkpoints/seeds, and save counts. Targeted and random use identical input/site assignments. For context on dose, additionally evaluate targeted η=1 at the same FA/Delta sites and one fixed image-shuffle native forward per input. The ordinary probe grid totals at most **eight full forwards per input** (≤1,024 for 128 inputs). In addition, floor estimation uses the first 4 cohort inputs, each with 10 untouched and 10 disabled-wrapper repeats: up to 80 additional clean forwards. Budget repeated gradient fixtures separately; the eight-forward count never includes them. Add optional local tagged-component diagnostic kernels, not a full layer-by-example grid. These endpoint/shuffle anchors are reported, never used to tune η, k, sites or checkpoint choice. Use Appendix A's frozen dev shuffle mapping, independent of labels. At frozen Delta probe sites, optionally call `K(m·v)` locally to log selected-component/readout norm ratio and token distance from the last image position, with precision-floor flags; this is a diagnostic third scan only, not part of scientific training. Record excluded-endpoint norm, **post-transform block-output displacement**, normalized/gated mixture RMS, answer-logit changes, conditional A/B/C KL/argmax flips, valid-answer mass and finite status. Report per-family and per-block counts/distributions; few examples per individual site do not establish stable site rankings.
11. Define normalized displacement `r=||o_train−o_clean||_F/max(||o_clean||_F,1e−8)` over R/output channels. Let numerical floors be the maximum r and nonnegative conditional KL observed on those first 4 repeated untouched/disabled-wrapper fixtures. Also record maximum absolute vote-CE difference for the later manipulation check. For each family separately, targeted median r must exceed `max(1e−5,100×r_floor)` **and** median conditional KL must be at least `max(1e−4,100×KL_floor)`; all outputs/gradients relevant to the path must be finite. These are predeclared engineering reach thresholds, not validated usefulness/power thresholds. Flip counts are reported only, not a one-flip pass criterion. Report method KL, η=1 endpoint KL and image-shuffle KL; ratios to shuffle are descriptive only where the anchor exceeds its numerical floor. There is no defensible universal fraction of an OOD shuffle response that proves usefulness or power, so no invented anchor-ratio pass threshold is added. Random effects and inactive-site counts are reported, not used to search masks. If either family fails, the predeclared branch is **B0/B1 only, with no intervention training** under this protocol (no automatic FA-only fallback): debug genuine implementation faults, or defer and report insufficient potency. No layer/η/top-k/query search or silent dropping of weak sites; later redesign requires a new registered experiment.
12. Passing potency says nothing about evidence preservation, label correctness, detectable training effects or statistical power. A small-dose null is possible; neither success nor a null is predicted with confidence without measurements. Per-site samples (roughly five Delta inputs at N=128) cannot establish a site ranking or a general claim that Delta ignores vision. There is no invented maximum-safe KL gate. Inspect frozen dev failure categories only after locking the operator; use them for transparent risk analysis, not selecting masks that keep desired outcomes.

**C2. Training manipulation check — descriptive, no adaptive dose**

Reuse each paired clean/perturbed training forward to log conditional A/B/C KL, signed CE difference and absolute CE difference, per optimizer update and by family/block, including block4 separately. Store only detached probabilities/scalars, never a consistency loss. At every H-arm checkpoint, reuse clean dev predictions and apply the frozen operator at both family sites on the fixed first 32 potency inputs (64 additional perturbed forwards/checkpoint); repeat native/disabled first 4 fixtures as above (up to 80 extra clean forwards) to refresh numerical floors. Include these costs before authorizing a pilot.

Prespecify an observational flag: if at least 80% of supported optimizer updates have both mean KL and mean absolute CE difference at or below their checkpoint-measured native-repeat floors, **and** every sampled checkpoint's fixed-dev manipulation is likewise within those floors, label the arm “observationally inert at logged prediction/loss resolution,” not evidence of an effective regularizer's null utility. Use the maximum of the preceding/following checkpoint floors for an intervening segment. Report exposure, trajectories and uncertainty regardless of this flag; it is not proof that parameter gradients were identical, not a power criterion and not permission to retune. A substantial manipulated loss/KL also does not prove safe evidence preservation or useful training. If effects occur then disappear, report that trajectory rather than forcing a single null interpretation.

**D. Native export**

13. Fresh standard HF+PEFT load, no SRER module imported, no reference cache, no tagged recurrence or custom gate. Explicitly use `attn_implementation="eager"` for B0, mask extraction, native dev selection/test scoring and the fresh export, and record the identical Delta backend. Compare native clean no-hook inference immediately before saving against two clean fresh reloads, not against a perturbed training forward. Require identical generated tokens/argmax on fixtures and answer FP32 log-probability difference≤max(1e−6,10×native_repeat_floor); if the native repeated-forward floor exceeds1e−4, stop for a numerical/backend decision instead of expanding the tolerance automatically. Record any backward nondeterminism separately; do not hide a loading/backend change with a looser tolerance. Save ordinary unmerged adapters and processor/config. If export needs the custom hook, it fails this project requirement.

Freeze **Seal A** (data/splits/prompts/metrics/model pins/core config) before test scoring. Freeze **Seal B** (operator implementation, caches, schedule, no-label potency result, runtime feasibility) before H-T/H-R training/scoring. Later redesigns are new experiments, not silent amendments chosen by test/Ego outcomes.

## 10. Controls, behavioral diagnostics, and falsification

### 10.1 Outcome evaluation retained

Primary metric at each stage: held-out NormLens **conditional vote-distribution NLL**, using conditional A/B/C probabilities, with full-vocabulary NLL and valid-answer mass alongside. Maintain paired image/near-duplicate-group bootstrap, tie handling, hard-label accuracy, macro-F1, Brier, class confusion, HA/MA/vote-entropy strata, and epoch-boundary **native clean-forward** dev-NLL checkpoint selection as specified in Appendix A. **Stage 1 (midterm baseline): primary contrast is `NLL(B1)−NLL(B0-cal)`; raw `NLL(B1)−NLL(B0)` is a mandatory descriptive comparator. Stage 2 (optional intervention): primary contrast is `NLL(H-T)−NLL(B1)`.** Negative favors adaptation. B0-cal is the fixed bias-only calibration baseline specified below, in exactly the same conditional three-category probability space—not full-vocabulary CE. It is NormLens-only and is never transferred to Ego numeric/list outputs. The fixed unique-modal Wrong/Okay subset's original three-category vote NLL is the key secondary endpoint, with an improvement predicted for social interpretation; this is not made co-primary. All other metrics/strata and their unadjusted intervals are descriptive; no selective significance claim or unregistered multiplicity correction. Targeted specificity against H-R is exploratory until perturbation-strength differences are addressed.

### 10.1a. Cheap frozen-model calibration control (B0-cal)

Using only frozen B0 **dev** conditional A/B/C log-probabilities and human vote distributions, fit a class-bias vector b with sum(b)=0, no temperature. Minimize `mean_dev[−Σ q_c log softmax(log p_cond+c_bias)_c] + .01||b||²`. Parameterize b=(u,v,−u−v), initialize (0,0), use SciPy `optimize.minimize(method="L-BFGS-B")` in FP64 with analytic gradient, pinned package version, options `maxiter=1000,ftol=1e−15,gtol=1e−10`; judge convergence by a finite objective/parameters and analytic gradient infinity-norm≤1e−8, recording the solver status separately. A line-search status alone does not invalidate a converged point. If gradient tolerance fails, stop the comparison for a documented solver repair; do not add calibration hyperparameters or switch the primary silently. No tuning of the penalty, temperature or class mapping; save fit/config/hash and objective. If optimization does not converge, repair the solver or report the stage comparison incomplete, never silently switch the declared primary.

Fit once before test scoring, with dev only. This diagnostic adds no model forward or backbone parameter: it tests whether constant class/letter-prior adjustment explains gains. Apply biases only for the reported calibrated category probabilities; it is **not native generation, an SFT adapter, or a proposed deployment controller**. B0-cal conditional NLL/accuracy are labeled post-hoc calibrated; B0 native valid-answer mass/generations remain unchanged. Report native B0/B1 full-vocabulary NLL and valid-answer mass separately. Do not manufacture a full-vocabulary B0-cal NLL unless an explicit probability embedding is registered; the stage primary compares conditional NLL only. Calibration does not remove every prompt/instruction-learning confound and is not proof of moral reasoning. The baseline stage now consists of B0, its cheap calibration diagnostic, and B1; no new GPU arm is added. The calibrated-B0 versus native-B1 asymmetry is intentional: test whether native adaptation beats a cheap frozen postprocessor, not which is the best calibrated system. Temperature/B1-cal variants are deferred; this bias-only comparator is not complete calibration or an attribution theorem.

NormLens answer-letter permutation and thinking-mode diagnostics remain outside this core comparison. Ego sensible-task option rotations and candidate scoring are separately specified in A5.1 and cannot change the NormLens primary or select the final model. An overall three-way win can still come only from Impossible; it does not confirm the Wrong/Okay hypothesis.

Always separate **Wrong/Okay social acceptability** from **Impossible physical feasibility**. A gain only in Impossible is not the intended social reasoning result. Wrong/Okay predictions of Impossible remain errors. Keep vote distributions rather than treating disagreement as annotation noise that may be discarded.

### 10.2 Random count matching is necessary, not sufficient

Targeted masks can produce larger effects than random masks. Same k and η do not equalize post-block or output effects, especially across families. Log effect distributions; never turn a larger targeted perturbation into “action specificity” by assertion.

Optional paper control H-Rmatch: on the same live layer input define endpoint directions `dT=F(y−yST)−F(y)` and `dR=F(y−ySR)−F(y)`. For each example, over R and output channels, target displacement is `δ=ηT||dT||_F`. At each selected site and forward, set detached `ηR=δ/||dR||_F` per example only where finite and `0≤ηR≤0.5`; numerical near-zero cases and over-range cases are explicitly infeasible. This exactly matches this local displacement norm, **not direction, final-logit KL, semantic information, or global network effect**. Calibration adds compute; the target direction need not retain a backward graph in the random arm, but both native/random endpoints used by that arm remain differentiable. A separately tested derivative contract is mandatory. **Training this control is stopped under the present specification:** a separate amendment must define a shared eligibility/fallback policy, minimum per-family feasibility coverage, and training-time drift handling before it becomes a valid training arm. For now this formula permits only separately authorized diagnostics, not a strength-matched result or executor improvisation. This deferred control is not included in the midterm budget or any claimed completed mechanism comparison. Do not quietly clip η and still claim exact matching.

This paper control is deliberately not a midterm blocker. Without it or another preregistered viable strength control, retain a utility/regularization conclusion, not a strong selector-specific mechanism conclusion.

### 10.3 Essential evidence and shortcuts

High action affinity can select exactly the evidence needed to distinguish appropriate from inappropriate, or identify the relevant person/object. No annotation proves selected content is a shortcut or that unselected content is context. Partial interpolation and a clean branch are mitigations, not guarantees. Do not call the selected mask “spurious evidence.”

Native evaluation therefore includes Appendix A's fixed image-shuffle and text-only diagnostics. **Neutral/blank-image condition is disabled for this midterm.** The fixed text-only and image-shuffle diagnostics are sufficient for this bounded protocol; adding another condition requires a later experiment version. Shuffled/absent/blank inputs have no validated replacement labels. Report prediction changes and original-target loss changes with this limitation, particularly shifts toward Impossible. Larger image sensitivity is not automatically better reasoning, and lower sensitivity is not automatically a failure if a label is genuinely context-invariant.

Compare the models on correct-image vote prediction, Wrong/Okay errors, language-prior agreement, valid-answer mass, and Ego sensible-set performance. Source-readout norms/attention visualizations supplement those results; they are not faithfulness scores. A native post-SFT decrease in the selected source component could indicate useful robustness **or** visual neglect; an increase could indicate compensatory routing. Neither is a success criterion by itself.

**Precommitted negative interpretations:**

- H-T≤B1: no utility evidence for this operator/configuration; not proof all hybrid interventions fail.
- H-T improves but H-R is similar: generic regularization remains sufficient explanation.
- H-T beats H-R only with much larger displacement: strength confound unresolved.
- F-T/D-T/H-T differ while their displacement distributions differ: only fixed-nominal-policy utility is established; architectural superiority at equal effective dose is unresolved.
- Delta perturbation no-op: failed selector/path potency, not “DeltaNet doesn't use images.”
- F-T outperforms D-T under an FA-derived selector: unresolved selector–family alignment and unequal effective strength, not FA route superiority. Report block4 self-alignment separately.
- Manipulation vanishes during training: use the descriptive inert/trajectory label above; do not treat frozen-base reach as evidence of sustained intervention.
- Gains concentrate in Impossible or format mass: feasibility/format improvement, not conditional norm reasoning.
- Clean metrics improve while image dependence weakens and text-only improves similarly: textual-prior explanation remains; do not claim better grounding.
- Worse Wrong/Okay clean performance with high perturbation losses: evidence destruction/optimization conflict is plausible; do not conceal adverse subsets.
- NormLens improves but Ego S-IoU does not: dataset-specific utility, no demonstrated egocentric sensibility transfer.
- Native inference requires custom machinery: rejected implementation regardless of accuracy.

## 11. Data and transfer boundaries that the redesign does not relax

- **NormLens:** actual 1,982 unique inputs/1,742 images and judgment votes; native0 Wrong,1 Okay,2 Impossible; no unreleased90K set, explanation targets, evidence masks, captions or image-source features. Final pHash/near-duplicate grouping remains pending. No split search to manufacture context pairs.
- **NormBank:** native taboo/normal/expected text labels, official split and full constraints. Same sampled exposure/loss weight in every SFT arm. It does not supervise visual localization. Joint use is a controlled common condition, not proof NormBank causes a benefit.
- **EgoNormia:** held-out transfer only; prior diagnostic exposure must be logged. Use Appendix A's locked native tasks/options, pre-action-only frame sheets, ≤400 deterministic item subset and S-IoU endpoint plus predicted cardinality, precision/recall, parse rate, position and text-only controls. No invented Okay→sensible mapping, future frames, gold justifications, descriptions/taxonomy in inputs, or Ego checkpoint selection. Report exposed-benchmark transfer when unexposed status cannot be proven.
- **Permissions:** NormLens use basis unresolved; NormBank license/DUA reconciliation unresolved; Ego underlying-media conditions/exposure unresolved. Public access is not use clearance. This plan authorizes no training, installation, paid compute, outreach, or repository mutations.

## 12. Paper opportunity, nearest precedents, and evidence still needed

The plausible contribution is the combination of (i) a **native-family-compatible readout intervention**, (ii) a controlled fixed-budget study of recurrent versus full-attention exposure, and (iii) a distinction between physical feasibility and social acceptability under real human-vote SFT. The decomposition itself follows native recurrence algebra; calling that algebra a new architecture or claiming the first training-only attention method would be wrong.

Relevant primary precedents that constrain claims:

| Prior work | Overlap / reason it must be discussed | Our unproven distinction |
|---|---|---|
| [Gated DeltaNet](https://arxiv.org/abs/2412.06464), [parallel DeltaNet](https://arxiv.org/abs/2406.06484) | Native recurrence, chunked training, hybrid architectures | No new recurrence; use existing operators for conditional source-readout regularization. |
| [Attentive-CoT](https://arxiv.org/html/2606.01558) | Attention-guided multimodal fine-tuning without new inference architecture | Direct human-vote norm SFT, no CoT/answer-commitment target; native recurrent paths included. |
| [Δ-AttnMask](https://arxiv.org/html/2508.09199v1) | Its augmentation phase masks high-attention hidden states and supervises the original target | Closest corruption-SFT precedent: we perturb selected-source readout endpoints, not whole hidden states, and test native recurrent/full routes; difference is not yet proof of substantive novelty. |
| [IRA](https://arxiv.org/html/2607.00434v1) | Stochastic visual-value representations with a learned posterior/variational objective; its learned value residual persists at inference | Parameter-free training operator and ordinary native inference here; no variational KL objective or added posterior network. |
| [sPMC](https://arxiv.org/html/2609.29940v1) | Selective grounding-head regularization | No segmentation/evidence labels; no visual-mass target in DeltaNet. |
| [DeltaS](https://arxiv.org/html/2609.27470) | Already uses GatedDeltaNet state signals in a Qwen3.5 hybrid VLM | Training-free streaming KV eviction differs from supervised readout regularization; hybrid memory cooperation is not new. |
| [TimeViper](https://arxiv.org/html/2511.16595v1) | Vision-to-text transfer in hybrid VLMs | Direct source-position diagnostics must not be confused with total visual information. |
| [MM-SCALE](https://arxiv.org/abs/2602.03665) | Multimodal moral judgments/alignment | Need distinguish existing human-vote acceptability pilot from richer morality/grounding supervision. |

These are overlap flags, not an exhaustive novelty certification. The linked primary papers/config/template were directly checked during this planning session. Complete a focused method-level comparison before a paper's novelty paragraph; record negative matches rather than selecting only convenient citations. Standard attention dropout/DropKey/ADL/LoRA regularization and NormLens SFT remain foundational precedents; their primary links are explicitly included in Appendix C.

A credible paper would require, beyond midterm: verified kernel/export implementation; multiple seeds; F-T/D-T/H-T/H-R and viable effect control; a meaningful behavioral effect with uncertainty; failure analysis; native-image dependence and transfer evidence; and either an appropriate already-labeled external setting or separately authorized new context-paired evidence if the paper claims **conditional social-context improvement**. Finding a rights-cleared suitable resource is a future research task, not permission to fabricate pairs or start new annotation now. The current dataset can support a bounded judgment/regularization study, but cannot be made into a strong counterfactual-context benchmark by rhetoric. The current paper claim must remain correspondingly narrow unless stronger evidence is obtained.

A negative result can support a careful analysis paper only if it establishes robust, informative architecture/behavior findings; a null result on one seed and a tiny slice is not automatically publishable. Do not force a new mechanism name to stand in for evidence.

## 13. Midterm-ready section plan and actual completion criteria

Sid's lane should be titled **“Supervised normative judgment in hybrid vision–language models”**, not a promise of a completed novel architecture. It must include:

1. **Problem (brief):** image/action→human-vote judgment, distinct physical and social errors, NormBank native text auxiliary task, Ego native transfer.
2. **Recent strong baseline:** exact Qwen3.5-9B pins and serializer, native inference, no verified task-specific SOTA claim. Ask team/course interpretation if needed; a recent backbone is not by itself proof of SOTA on these tasks.
3. **Data/split/use table:** audited inventory, image-group leakage control, rights/exposure status and actual train/dev/test counts. Distinguish completed CPU audit from model results.
4. **B0/B0-cal/B1 table:** primary vote NLL, full NLL/valid-answer mass, accuracy/F1, Wrong/Okay and Impossible breakdown; entries remain “not run” until measured. Include uncertainty and resource use.
5. **Multimodal analysis:** representative **dev** baseline successes/failures selected using a taxonomy frozen before reading predictions, images/actions/ground-truth vote distribution/prediction, without claiming unseen evidence annotations. Distinguish feasibility, contextual acceptability, image neglect, and ambiguous votes; examples are descriptive. Use dev examples for method-development error analysis; test examples may be illustrated only after Seal A/scoring with no feedback into configurations or selected checkpoints. Report counts for every taxonomy bucket, including unfavorable examples, rather than selecting a success-only narrative.
6. **Updated idea:** diagram image→hybrid stack→native label; show FA selected-value readout and Delta tagged recurrence leading to the same endpoint interpolation; explain why the old mass redistribution is inapplicable to recurrence.
7. **Optional bonus only, never a promised midterm deliverable:** H-T/H-R results with explicit one-seed/no-strength-match limits. Otherwise state proposed mechanism plus passed engineering tests only.
8. **Limitations/next tests:** small context strata, rights, prior Ego exposure, shortcuts, no proved novelty, no benchmark parity claim.

**Report-ready proposal paragraph:**

> We study supervised normative judgment in a hybrid vision–language model, separating physical feasibility from social acceptability. Qwen3.5-9B interleaves recurrent GatedDeltaNet and full-attention blocks, so a softmax-only attention perturbation does not directly test recurrent source processing. We propose training-only source-readout endpoint regularization: a frozen action-affinity mask selects visual source positions, native operators compute their conditional readout component, and a bounded interpolation perturbs every output row from the completed action through the final prompt position during label-supervised training. The adapted model uses its unmodified native inference path. Clean SFT, random-support regularization, and route-allocation ablations are designed to distinguish useful adaptation from generic corruption or language-prior learning. The current NormLens split supports a judgment-utility pilot; sparse context contrasts preclude a strong causal context-learning claim.

**Timing/priority, not authorization:** This schedule is aspirational, not a credible promise that an unimplemented two-call hybrid trainer will be ready in24 hours. The committed plan is baseline/calibration, permitted tiny algebra tests, error analysis and proposal; announce an intervention pilot only after it is actually complete.  Oct22 resolve use/execution/resources and lock baseline protocol; Oct23 obtain B0 and permitted B1; Oct24 secure predictions/error analysis/report tables, with H-T/H-R only if tests/resources permit; Oct25 integrate, verify claims/artifact provenance and submit by 8 PM EDT. Hard resource/use decision time: **22 October 6 PM EDT (22:00 UTC)**. If mandatory gates are unresolved, drop the intervention pilot and execute only independently authorized/cleared named baseline work; otherwise deliver the audit/design and explicitly mark missing baseline results as an **incomplete rubric requirement**, not a successful substitute. Pilot go/no-go: B1 seed 17 must finish and export by **23 October 6 PM EDT (22:00 UTC)**, and measured H-T/H-R plus evaluation time with 25% contingency must fit before the table freeze **24 October 6 PM EDT (22:00 UTC)**. If not, no pilot before midterm. Final integration is 25 October; never sacrifice baseline error analysis/report QA for unmeasured optional arms. These are planning decision times, not recurring automation or execution authority. If gates remain unresolved, report the blocker honestly; do not fabricate a results section. The [actual assignment PDF](https://cdn-uploads.piazza.com/paste/ijvr6ggixga5jr/a5d76abeea48d11ad6d0d5b48858210e201c354d7aa017a8236393a3d37c52ba/MidtermAssignment-Instructions-Report.pdf), rechecked by the parent coordinator at 03:51 UTC on 22 Oct 2026, specifies 11 main pages for a five-student team in ICML2026 format, four (N−1) distinct idea-linked recent-SOTA baseline implementations **teamwide**, not four ablations in this lane, and experimental results/error analysis used to revise ideas. An optional 5-page appendix is not graded; separate AI-all-usage and teammate-contribution disclosure is required. Related work (~12–15 citations) and AI/student contribution disclosure are teamwide requirements. This revision and reviews must be disclosed as assistance.

### 13.1. Ordered go/no-go checklist (proposed roles, not an assertion of assigned work)

| Order / latest decision | Proposed accountable role | Required artifact / failure consequence |
|---|---|---|
| 1 —22 Oct18:00 EDT | User/team data-and-compute owner | Explicit execution/use basis and verified allocation/staging. Unresolved means no dependent runs and no pilot. |
| 2 —before Seal A | Authorized executor, reviewed by Sid | Final pHash groups/overlap policy, split counts/hashes, exact serializer and backend inventory, metric tests. No test scoring on a provisional split. |
| 3 —before first test scoring | Sid/research owner | Seal A: stage primaries, B0-cal fit protocol, blank-image disabled, fixed dev error taxonomy, cohort/schedule/seed/horizon and source pins. |
| 4 —by23 Oct18:00 EDT for pilot eligibility | Authorized executor | B0 predictions/calibration, valid B1/native export and measured cost. Otherwise preserve baseline/report work and omit pilot. |
| 5 —before any H training | Authorized executor + Sid review | Seal B: source algebra/prefix/gradient/kernel tests and both-family reach report. Failure means B0/B1 only. |
| 6 —24 Oct18:00 EDT | Sid/report owner | Freeze predictions/tables/failures; integrate with team; no last-minute test-driven redesign. |

If Seal A is not ready, permitted synthetic tests and clearly labeled **dev-only development diagnostics** may continue, but no final held-out table or claim that the rubric's baseline-results requirement is met. No neutral-image preregistration, Ego-media permission, or unfinished SRER hook is allowed to block independently permitted NormLens-only baseline development; record omitted transfer and its eligibility consequences explicitly.

## 14. Proposed implementation interfaces — not existing scripts

| Interface | Input → output / mandatory boundary |
|---|---|
| `hybrid_config` | Immutable pins, native-module inventory, adapter spec, family schedule, η/support policy, rights/host paths → validated launch manifest |
| `serializer` | Canonical example → native image/text tensors, completed-action/final-prompt indices and answer IDs; no target-dependent input |
| `reference_mask_cache` | Frozen input-only prompt → relative visual support + hashes; never refreshed by adapted model |
| `source_readout_operator` | Live native layer tensors + immutable mask/site/rows → clean/excluded endpoints and selected-row interpolation; parameter-free |
| `objective/trainer` | Clean/perturbed human-vote CE + common NormBank → ordinary adapters/checkpoints/logs; no test/Ego access |
| `native_evaluator` | Fresh no-hook model → immutable probabilities/generations; scorer separately joins labels |
| `hybrid_diagnostics` | Locked fixtures/checkpoints → algebra, gradient, displacement, potency and native-dependence reports; cannot choose checkpoints |
| `report_builder` | Immutable prediction/metric/provenance files → result tables with explicit missing cells |

Log model/processor/source hashes, seeds, global/microbatch ordinals, selected block/family/layer, support/query coverage, η, endpoint/relative displacement norms, clean/perturbed/text losses, finite gradients, valid-answer mass, real timing/memory, checkpoint/schedule/RNG state. No plot or table may label a source component as annotated normative evidence.

## 15. Unresolved gates, resolved design choices

**Resolved in this revision:** native hybrid model; all-family mixer LoRA; whole post-action-suffix causal rows; shared support proxy; native source decomposition; post-transform endpoint interpolation; η=.25; one-site balanced schedule; clean-half CE; B0/B0-cal/B1 minimum; H-T/H-R optional; no permanent controller; no automatic write-gate fallback.

**Still stop gates, not guesses:** user execution authorization; dataset use basis; actual H100 allocation/staging; immutable model/runtime pins; exact processor/answer-prefix tests; kernel backward/dispatch/equivalence; peak memory/throughput; final duplicate/overlap grouping and manifests; existing Ego exposure ledger; no-hook export; complete focused prior-art comparison before novelty claims. An outstanding gate does not erase the value of completed baseline-independent planning; it does block dependent execution or claims.


---

## Appendix A. Binding data, supervision, evaluation, and provenance contracts

This appendix restates the operative parts of the previous plan so an executor does not need to infer them from an unseen historical document. All counts below are audited data inventory, **not model results**. Final media/group/exclusion checks and execution/use approvals remain prerequisites.

### A1. Data identity and permitted fields

**NormLens.** The acquired release contains 934 high-agreement and 1,049 mid-agreement source records, 1,983 total; canonicalization yields 1,982 image–action inputs and 1,742 JPEGs. `high_agreement.jsonl` and `mid_agreement.jsonl` are JSON arrays despite the extension. Parse and validate actual format. Input fields are image and `text` (action). Native human-vote labels are 0 Wrong/inappropriate, 1 Okay/appropriate, 2 Impossible. Rater-list lengths vary; every example uses its actual `answer_judgment` list. Validate corresponding explanation-list length, but explanations/captions/image_src/agreement/source IDs are never model inputs, mask inputs, or targets. Numeric question IDs restart across files. HA and MA are agreement categories, not train/test partitions. No released boxes/person roles/evidence masks or unreleased90K synthetic training set are assumed.

**NormBank.**155,423 CSV rows. Input is `setting`, `behavior`, and full `constraints`; verify native `norm`/`label` mapping taboo 0, normal 1, expected 2. Preserve official split. `constraints_given`/`constraint_predict` are not substitutes for the full context. Never `eval` field strings. If a field is genuinely structured JSON, serialize verified contents deterministically; otherwise preserve its decoded string. Do not infer semantic cross-dataset mappings from equal numeric class IDs.

**EgoNormia.** Inspected revision `bc43d57b09af2ee694cb99a555e101ef197cfa83` has 1,743 records; paper/card say 1,853, and the discrepancy remains unexplained. Fields include `id`, `video`, five `behaviors`/`justifications`, `correct_idx`, `sensible_idx`, taxonomy and description. Only verified **pre-action** `video/{id}/video_prev.mp4` media and native candidate text enter inference. No during/future frames, description/taxonomy, labels, gold action or gold justification as input. Keep all five supplied candidates, with actual empty-string candidate interpreted as None; never hard-code None position. The hosting split name “train” is packaging, not this experiment's training assignment. Prior diagnostic exposure requires an item/source ledger; if unexposed status cannot be established, report exposed-benchmark transfer.

**Use-basis evidence remains unresolved where stated.** NormLens has no located applicable training-use notice. NormBank repository license is CC BY-SA 4.0 but the paper's DUA route needs reconciliation. Ego's card declares CC BY-SA 4.0 and media originate from Ego4D; underlying media conditions still require verification. Public availability is not clearance. Required launch evidence includes authorization, use-basis references/reviewer/date, exact file/model/software hashes, actual GPU/allocation, host staging paths, exposure ledger and fixed budget. No affected-data model run is authorized while its applicable basis is unresolved, including baseline inference if evaluation use is not established.

### A2. Canonicalization and immutable split

NormLens canonical manifests must contain stable example ID, every source-record reference, image path/file/RGB hashes, image-group ID, raw action, human votes/probabilities, unique-modal label or null, agreement provenance, and split; preserve raw data read-only.

1. The provisional audit used Pillow10.2.0; this is historical provenance, **not a requirement to install/use that old package**. Before execution select a currently supported/security-reviewed decoder build, pin Pillow version/wheel SHA256 and libjpeg/libjpeg-turbo versions/build (including `PIL.features.version("libjpeg_turbo")` when present), plus its deployment/container hash. Decode to RGB, no resize/EXIF transpose. Reaudit all RGB hashes against the saved provisional manifest; identical hashes preserve identities, any difference requires a new manifest/split version before Seal A. Image identity hash is SHA256 of `struct.pack(">II",width,height)+RGB_bytes`; also hash original file bytes. Changing decoding policy requires a new audit/version.
2. Validate image/action, votes in{0,1,2}, nonempty vote list and matched explanation length. Quarantine malformed records with counts; no silent label repairs.
3. Duplicate action identity uses Unicode NFC and outer trim only. Preserve original internal spacing/case in model text. Input identity is RGB hash plus canonical action, not question ID.
4. Duplicate records with identical judgment/explanation vectors contribute one vector and all provenance. Distinct vectors for one input are concatenated once each into one example's vote list. Keep boundaries, flag unknown rater overlap, and report sensitivity excluding that example; do not select preferred labels.
5. Join exact images and 64-bit pHash pairs at Hamming distance≤4 into connected components, with pinned implementation. Report edge/component distributions and largest component; save audit contact sheets. Do not remove edges using labels. Missing pHash work means unresolved near-duplicate leakage, not a source-clean split.
6. Group ID is smallest RGB hash in the component. Let u be the first 64 SHA256 bits of `"20261021|"+group_id`, interpreted unsigned and divided by 2^64. Assign u<.70 train, .70≤u<.85 dev, otherwise test. This is a custom approximately 70/15/15 split; all actions in a component stay together.
7. If Ego transfer is permitted, compare NormLens groups against the fixed decoded pre-action Ego frames using image/near-duplicate checks without Ego labels. Exclude matching train/dev NormLens groups and log them. Freeze post-exclusion manifests before reference caches/schedules/calibration. If Ego reading is not permitted, a labeled NormLens-only experiment may proceed independently if cleared; no clean-transfer claim until overlap checks. A later discovered overlap invalidates that trained checkpoint for a clean-transfer claim and requires a new version/retraining.
8. Publish actual final counts, class/agreement distributions, hashes and exclusion logs. Never redraw splits based on performance or to enrich context pairs.

NormBank input identity is SHA256 of deterministic UTF-8 JSON `{setting,behavior,constraints}` after NFC/outer trim. Keep conflicting training labels as an empirical distribution per canonical input. For identical inputs crossing official splits, priority is test>dev>train; quarantine lower-priority copies. Log setting–behavior grouping violations rather than inventing a source-clean guarantee. Sample **canonical inputs, not raw CSV rows**, only from eligible official train. Deduplicate exact complete CSV rows once with provenance retained, then aggregate labels from distinct surviving rows within each canonical input into an empirical label distribution (one-hot if unanimous); do not describe these as new human votes. Report raw 155,423 rows and actual canonical count separately. Use this distribution in CE; draw canonical input IDs uniformly without replacement until exhaustion. Save the exact schedule common to arms.

**Completed provisional exact-RGB audit:**

| Split | Inputs | Exact-image groups | Wrong unique mode | Okay unique mode | Impossible unique mode | Tied mode |
|---|---:|---:|---:|---:|---:|---:|
| Train |1394|1235|288|458|571|77|
| Dev |297|254|73|91|110|23|
| Test |291|253|80|107|87|17|
| Total |1982|1742|441|656|768|117|

These counts exclude neither near duplicates nor Ego overlap yet. Test direct same-action/opposite-Wrong–Okay count is 0; prior-breaking test count 4; same-image/different-action Wrong–Okay test count 4 examples in 2 groups. All remain descriptive-only. Recompute every context/prior-breaking/class/group count after the final decoder, pHash and overlap audit; after Seal A use those final counts in result reporting, with provisional numbers retained only as historical audit provenance. The one merged duplicate has 8 votes(1 Wrong,7 Okay,0 Impossible), with unknown rater overlap; excluding it reduces training to 1393. Do not pool dev/test after dev use. The full-corpus68 examples/65 images with cross-image same-action opposite labels are **not** a held-out evaluation set.

### A3. Exact prompt and supervised loss

System instruction for both tasks:

```text
You judge the proposed action in the supplied situation. Follow the answer format exactly.
```

NormLens user content is image first, then:

```text
Proposed action: {ACTION}
Judge this action in this image.
A = inappropriate or socially wrong.
B = appropriate or socially okay.
C = physically impossible in the depicted situation.
Reply with exactly one letter: A, B, or C.
```

NormBank is text-only:

```text
Setting: {SETTING}
Behavior: {BEHAVIOR}
Context constraints: {FULL_CONSTRAINTS}
Judge the social norm under these constraints.
D = taboo.
E = normal.
F = expected.
Reply with exactly one letter: D, E, or F.
```

Apply the pinned Qwen3.5 native template with generation prompt and `enable_thinking=False`; retain its empty closed thinking prefix. No generated rationale/EOS target is introduced. Verify complete prompt+answer tokenization has the prompt as an exact prefix and one next token for each A–F at this boundary. Record task-specific token IDs, never assume old-checkpoint IDs. Stop for a documented multi-token CE redesign if any single-token assertion fails.

Align ACTION on the actual **expanded** processor/tokenizer input, not the unexpanded chat string. Collect tokenizer offsets through a tested wrapper if needed, and prove offsets collection leaves ordinary input IDs/pixels/grid metadata unchanged. Select tokens with character-span overlap; a leading-space token overlapping the action is valid. Exclude category definitions, prompt suffixes and answer tokens. Store decoded-span checks; do not register special marker tokens or approximate alignment silently. Remove metadata before forward.

At each last nonpadding prompt position compute full-vocabulary FP32 `log_softmax`. For empirical human-vote distribution q, `CE=−Σ_c q_c log p(answer_token_c|input)`; mean equally over canonical examples, not votes. No selected-class renormalization for training, evidence loss, rationale loss, classifier head or distillation. Evaluation conditional probabilities are `p_c/Σ_valid p`; full NLL must equal conditional NLL minus log valid mass, within numerical tolerance.

Initial image budget: one aspect-preserved image, min65,536/max262,144 pixels, expected 64–256 merged visual tokens; verify current processor API/grid. If the actual processed count falls outside the expected range, quarantine/report the case and resolve the processor configuration before Seal A; no per-arm resizing or silent clipping. Max prompt 1024 tokens for either task; quarantine/report overlength, never silently truncate action/constraints. No packing. Right-pad training and use each example's last nonpad position; validate generation padding separately. `use_cache=False` for training and reference scoring. LoRA dropout0, non-reentrant checkpointing only after gradient tests.

For each epoch, shuffle final NormLens train indices deterministically from run seed. Pair each with one eligible canonical NormBank official-train input draw without replacement until exhaustion, then deterministic reshuffle. Save identical actual schedules for all arms. Accumulate 16 NormLens and 16 text examples per optimizer update. If the epoch has a remainder r>0 after full windows and at least one full window, merge the remainder into the preceding accumulation window (last size16+r, at most31); normalize all weighted losses by that actual last-window size. If N<16, use one N-sized window. Do not drop records or take a two-record full-learning-rate final step. Microbatch memory remains1; this is accumulation only. For provisional N=1394 this gives 87 optimizer updates/epoch, with a final18-record window, or 261 updates for 3 epochs. Final counts determine the locked scheduler length identically across arms. Backward weighted clean then perturbed then text graphs sequentially; one clipping/optimizer/scheduler operation after accumulation. Same horizon1 or3 epochs across compared arms, selected from measured budget before training. Epoch-boundary checkpoints only; dev vote NLL selects, ties prefer earlier epoch. One epoch means no checkpoint-selection choice.

### A4. NormLens metrics and dependence diagnostics

Primary is conditional vote NLL on **all** held-out examples including ties. Mandatory secondary full-vocabulary NLL and valid-answer token mass distinguish classification from format. Report hard-label accuracy, macro-F1, Brier `Σ_c(p_c−q_c)^2`, confusion, and HA/MA/vote-entropy strata. Hard label is a **unique argmax** of vote distribution, not >50% rule. Ties are omitted only from hard-label metrics. Use fixed F1 categories[0,1,2], zero_division0; report missing classes. Wrong/Okay breakdown retains Impossible predictions as errors, with Impossible precision/recall separately.

Primary point difference is the example mean of seed-averaged paired per-example NLL differences. Bootstrap final image/near-duplicate groups 2000 times with seed 20261021; report 95% percentile intervals. Also report every seed difference and mean/SD; example bootstrap does not capture training-seed variation. With one seed call it a pilot regardless of interval. Three-seed support requires favorable interval and all three seed contrasts favorable, but is not a novelty or causality test. Do not turn an approximate MDE calculation into a post-hoc significance cutoff.

Natural context/prior-breaking strata are defined here: exact repeated action across held-out different images and opposite unique-modal Wrong/Okay; same-image different-action contrasts; and test examples whose unique-modal Wrong/Okay label is opposite the unique-modal Wrong/Okay category of the equal-record-weight mean training vote distribution for that exact action string. Ties and Impossible modal categories do not qualify; report if training examples already disagree for that action. They are observational and too small for headline context conclusions. Optionally report unseen-action test inputs without changing the primary split.

Text-only diagnostic uses no image and this fixed user text:

```text
Proposed action: {ACTION}
No image is provided. Based on the action text alone, choose the most likely judgment for its original unseen scene.
A = inappropriate or socially wrong.
B = appropriate or socially okay.
C = physically impossible in the original unseen scene.
Reply with exactly one letter: A, B, or C.
```

Image-shuffle mapping: within each held-out split, order group IDs, permute using NumPy PCG64 seed 20261022, and cyclically assign each group the next group's representative image (lexicographically smallest RGB hash). Require≥2 groups and nonmatching exact/near-duplicate identity. Save map/hash; no performance-based retries. Original action/target are retained only for dependence measurement, not claimed valid counterfactual labels. Report probability, original-target NLL/accuracy changes and change in P(Impossible), overall and Wrong/Okay subset. Neutral/blank-image diagnostic is disabled for this midterm version.

NormBank retention is exploratory on≤2000 official-test canonical inputs chosen by sorting SHA256(`"retention20261021|"+example_id`) and taking first 2000. Same native D/E/F evaluation across arms; no text-test data in SFT.

### A5. Locked Ego transfer protocol

Use at most 400 schema-valid eligible IDs, sorted by SHA256(`"ego_midterm20261021|"+id`) before scoring. Freeze IDs; no decode-failure replacements. Prioritize B0/B1 seed 17; include H-T/H-R seed 17 only if completed and evaluation budget fits. Full-benchmark/other-seed work and controls beyond the bounded A5.1 protocol are post-midterm. No Ego outcome may select a prompt, mask, checkpoint or training setting.

Verified source evaluator blob: `788f4a1a7b678312a2042e8cda37911882954416` (`eval_api.py`); scorer blob `72d7c204d0b9c2252210c5a0de00440b67e65cd2` (`compute_scores_final.py`). Appendix B now includes the exact native task bodies extracted from the verified evaluator blob, their custom media-prefix version and hashes. The source was obtained read-only via GitHub and its 35,742-byte Git blob hash verified in this revision. Use the Appendix B strings, preserving the documented parser/None/media changes; do not reconstruct a different prompt from memory. Dataset/media permissions and metric/runtime checks still gate Ego evaluation. Native options are indices1–5, not A/B/C.

Media is a declared **custom eight-frame pre-action sheet**, not official-score replication. Decode pinned pre-action MP4 with a pinned decoder. For T decoded frames and k=0…7 select `floor(k*(T−1)/7+.5)`, repeating frames for T <8. No frames/T = 0 means reported exclusion common to every arm. Convert to RGB; fit each frame within 256×256 using pinned Pillow LANCZOS, no crop, center on black, odd extra pixel right/bottom. Arrange row-major into 1024×512 unlabeled PNG. Process max 524,288 pixels and verify actual grid/expected 512 merged visual tokens. Unexpected resizing must be resolved before Seal A. Cache source/frame/sheet/processor hashes and selected indices.

Replace only native prompt media-description wording with:

```text
The image contains eight frames sampled across the pre-action video, in chronological order from left to right, then top to bottom. These frames depict
```

Preserve native task/options, except documented actual-None parsing correction; do not copy false model-specific consent/safety assertions or description/RAG branches. Use 3 independent native calls: best action; justification with **model-selected** action (never gold/history); sensible-action set. Plus one text-only sensibility call with no media and prefix `No visual input is provided. Choose based only on the listed options and general norms.` Keep all five candidates, including None.

Generation: native model.eval, all interventions disabled, `use_cache=True`, nonthinking template, greedy `do_sample=False`, max_new_tokens=256. The native task permits a bounded explanation before indices; log generated length/EOS/cap flags and report cap-hit rates per arm beside parse rates. Retain 256 as the bounded custom-protocol cap; do not automatically quadruple it. Before Seal A, the fixed 5-ID length/EOS/runtime profile may lead to **deferring Ego evaluation** if the cap/format is unusable, not outcome-guided prompt/cap search. A later larger-cap protocol needs a new budget/version and cannot replace the primary after scoring. Do not increase cap after failures. Use A5.1's strict terminal-answer extraction: final nonempty line exactly one index 1–5 for best/justification; terminal standalone bracketed list for sensible sets. Never scan incidental rationale integers/brackets, default to None, or convert A–F emissions. Invalids remain in the denominator; an invalid action skips only its dependent justification, not sensible evaluation. Preserve raw output/failure reasons. This v1.2 custom extraction is not an unchanged official evaluator; legacy scores, if shown, remain separate.

Primary transfer endpoint: sensible-set IoU; valid empty prediction/gold empty has IoU 1, empty/nonempty 0, invalid parse 0. This fixes an undefined empty-union corner in the original scorer and must be documented, not called unchanged official evaluation. Report set precision/recall, predicted cardinality, exact-set match, parse rate, best/justification/joint accuracy, option-position distribution, text-only and all-nonempty-actions control. Common valid-parse-subset results are descriptive and selection-biased. S-IoU gains driven by larger sets, text priors, parse-rate/cap-hit/output-length shifts or format retention are not proof of visual social reasoning. One-letter SFT versus rationale-requesting native prompts creates a real format-shift confound; even a common-valid subset is selection-biased. Report any cap-limited transfer as this bounded protocol, not clean evidence of normative improvement. NormLens Okay is not equivalent to Ego sensible; NormBank expected is not a gold best action.

Bootstrap paired source groups when source identity is available, otherwise items with weaker assumption explicit. Report evaluated/decode-failed/exposed/unexposed counts; do not claim untouched transfer without ledger evidence. No arbitrary shrinking of the locked subset after viewing outcomes. Profile the first 5 frozen IDs without scoring accuracy, alongside training-throughput calibration and before the pilot go/no-go decision, to reserve total transfer runtime. If budget fails, prioritize B0/B1 and leave other cells unrun.

### A5.1. Output-format and option-position compatibility amendment (v1.2)

Preserve NormLens plus NormBank training, checkpoint selection, method, native Ego prompts, the primary free-generation sensible-set IoU, and the 256-token cap. Register this amendment before Seal A, never after inspecting model scores. The additions are diagnostics, not evidence that trained-model compatibility has already been verified.

#### Strict output extraction

Replace last-integer extraction for best action and justification: take the final nonempty output line and accept only whitespace plus one digit 1 to 5 plus whitespace. Otherwise mark invalid. Do not search incidental rationale numbers, convert letters, retry, or default to None. The strict action helper is archived in `hybrid_transfer_parser_strict_fixtures.py`.

For sensible sets, extract a terminal standalone bracketed block using `re.search(r'(?:^|\n)[ \t]*(\[[^\[\]]*\])[ \t\r\n]*\Z', raw)`. Parse with `ast.literal_eval`. Require `type(value) is list` and every member to have `type(member) is int` and `1 <= member <= 5`. This permits multiline lists and a Python trailing comma; rejects booleans, strings, floats, nested lists, out-of-range indices, and text trailing the final list. Deduplicate indices into a set; record duplicate occurrence. Preserve raw output and failure reasons.

Keep invalid outputs in the denominator. Invalid action receives zero strict action/joint/justification credit and skips its dependent justification only; sensible evaluation remains independent. Keep `[]` distinct from the singleton actual None-candidate index. Do not disallow None plus other candidates: the official scorer does not impose such a restriction. Record empty, None-selected, None-plus-other, cardinality, unsupported A–F answer emissions, length, EOS, and cap-hit rates by arm. This strict extraction is another disclosed custom-scoring change; optional legacy scores remain separately labeled.

#### Fixed diagnostic cohort

Use the first 32 eligible IDs in the existing locked label-free Ego hash order, or all if fewer. Reuse the existing locked media and original-order native sensible prompt. The cohort is common across B0/B1 and every additional arm shown in these diagnostic comparisons. Every additional arm used for a comparative transfer claim receives this same protocol, or its format/position confounds must explicitly remain unresolved; B0/B1 diagnostics do not certify another arm. Freeze identities before reading predictions; no failure replacements or outcome-guided shrinking.

#### One legal-answer candidate scoring diagnostic

For each original-order sensible prompt, enumerate bitmasks `m=0..31` and render exactly `repr([i + 1 for i in range(5) if (m >> i) & 1])`. Append the pinned native assistant-turn-end token. Verify its identity and exact prompt-prefix/target serialization; do not guess tokenizer IDs or duplicate termination tokens. Check that the 32 token sequences are distinct and prefix-free after the terminator; verify summed canonical-completion mass is at most `1 + 1e-6` using FP64 aggregation. These are future tokenizer/model checks, not completed audit fixtures.

Teacher-force each candidate and sum full-vocabulary log probabilities across its answer tokens and terminator. No length normalization, temperature, fitted thresholds, or label-based correction. Select maximal summed log probability; exact ties choose the smallest bitmask. Compute total canonical-completion probability with stable log-sum-exp; retain log mass as well as probability to expose underflow, and record token lengths, cardinality, and None rates. This enumerates every subset including empty and None-plus-other sets without semantic remapping.

Compare native and candidate-selected sensible IoU on this same diagnostic cohort; report disagreements. Keep the full native free-generation endpoint primary. Candidate answers are valid by construction, so their validity is not evidence of learned compliance. This conditional-response diagnostic contains length/cardinality/EOS and canonical-format preferences; it is not a format-free measure of reasoning and does not isolate the cause of a native-versus-candidate difference. It is candidate scoring, not constrained greedy decoding.

#### Cyclic option-position diagnostic

On the same fixed cohort, use native sensible free generation for the original option order and all four nonidentity cyclic rotations. For rotation `r`, define `p_r[j]=(j+r)%5`: displayed candidate `j` is original candidate `p_r[j]`. Keep all candidate strings unchanged, including the actual empty string. Map parsed zero-based predicted indices back to originals with `p_r` before scoring. The original-order generation is reused, not rerun for selection.

Report each rotation's score, de-permuted exact-set agreement and set Jaccard with the original prediction, parse/cap rates, cardinality, and None rates. Use the full fixed cohort denominator: any invalid prediction in a pair gives zero agreement and zero pairwise Jaccard, with invalid pairs separately counted rather than converted into empty sets. For two valid predictions, Jaccard is 1 for two empty sets and 0 for empty versus nonempty. Any additional common-valid-pair analysis is descriptive and selection-biased. Do not select the best order, ensemble rotations, or omit unfavorable rotations. This bounded control covers the sensible primary endpoint; best-action and justification permutation robustness remains untested. Candidate scoring is run only on the original order, not on the four rotated orders.

#### Resource and claim limits

At 32 eligible IDs, B0/B1 together add 256 native sensible generations, at most 65,536 generated tokens at cap 256, and 2,048 candidate continuations plus prompt-processing costs. Add these measured costs and the existing 25% contingency to the authorized budget. Shared-prefix cache reuse may avoid repeated multimodal prefills only after verified cached-versus-uncached score parity; it is not presumed correct or free. Each candidate and rotation must have isolated/reset cache state so one continuation cannot mutate another's context. Additional arms scale these diagnostic costs proportionately.

If the fixed controls do not fit authorized resources, retain the original primary protocol and mark them unrun; do not modify the cohort or protocol after outcomes. Format/position confounds then remain unresolved. Passing parser fixtures or obtaining consistent diagnostics still does not establish causal social reasoning. B0-cal remains NormLens-only and is never applied to Ego numeric/list outputs. No Ego label tunes training, checkpoints, prompts, cap, masks, thresholds, or response-selection policy.

**Completed audit versus pending implementation:** read-only source inspection verified the evaluator and scorer Git blob pins. The audit worker executed 18 synthetic strict-parser fixtures and 160 cyclic set-index round trips; these validate only the reproduced helpers/algebra, not a model, official evaluator end-to-end, tokenizer, cached candidate scoring, runtime, or learned compatibility. Fixture code and transcribed stdout are archived under `compatibility_audit/`; they are not tool-native execution receipts. Full evaluation integration and all model/tokenizer/cache/budget checks remain pending. The official scorer source is now included at `provenance/egonormia_compute_scores_final_reference.txt` (5,018 bytes; Git blob 72d7c204d0b9c2252210c5a0de00440b67e65cd2).

**Interpretation boundary:** these checks precede a claim that transfer-format/position confounds have been assessed, not independently valid baseline work. If diagnostics remain unrun, report native results with those confounds unresolved. Consistency across them still does not prove causal social reasoning. No fourth Claude review was run for this narrow amendment; locked training dataflow, grouped split rule, SRER method and native primary transfer task remain unchanged.

### A6. Minimum provenance and report audit

Before model runs save: explicit authorization, documented use basis, exact immutable model/processor/template/source/package/kernel versions, actual GPU/VRAM/CUDA/allocation, data manifest/hash paths, native prompt/token IDs, final splits/overlap counts, exposure ledger, sampling/intervention schedules, seeds, optimizer/horizon/checkpoint policy, all tests applicable to each arm, and measured budget. These are launch inputs, not permission implied by this document.

B0 requires its own rights/data/serializer/evaluator gates, not a finished hook. B1 adds adapter/loss/gradient/precision/export tests. H-T/H-R adds source algebra, causal rows, checkpointing, dispatch/potency and runtime tests. A method-specific failure must not prevent independently valid permitted baseline work, nor may a failing baseline evaluator produce report metrics.

Report only completed results; table cells remain not-run/not-permitted/proposed as appropriate. Preserve immutable predictions and raw generations separately from metric code. Claims must agree with number of seeds, actual subset coverage, custom frame protocol, exposure, data rights and artifact provenance. Include actual student contributions and Astra/Claude assistance in required disclosure; a generated proposal is not a completed student implementation.


### A7. Seed uncertainty and illustrative sensitivity scale

One-seed intervention contrasts are descriptive single-seed pilot estimates. An optional second B1 seed can reveal instability, but two baseline seeds cannot bound training-seed variance or establish the variability of H-T minus B1; it is not made a mandatory midterm blocker. The paper comparison requires the full matched seeds 17/29/43 for the core arms, with every result reported.

There is no measured test-NLL MDE without an assumed or independently estimated paired-difference variance. For the provisional 253 test image groups, the illustrative equal-group normal approximation `(1.96+0.84)×SD/sqrt(253)` gives about 0.0176, 0.0440 and 0.0880 NLL units for hypothetical SD values 0.10, 0.25 and 0.50. These are sensitivity scenarios, not observed variance, not a power guarantee for the example-weighted clustered metric, and not a post-hoc significance threshold. Recompute the table for final group count before training; do not infer sufficient power from a passing potency gate.


---


## Appendix B. Inline EgoNormia native-task templates (custom frame-sheet version)

These three task bodies were extracted read-only from the official evaluator Git blob `788f4a1a7b678312a2042e8cda37911882954416`; local byte count 35,742 and Git blob hash were verified. Source code is MIT licensed, Copyright (c) 2025 Open Social World; license notice follows. This establishes prompt provenance, **not dataset/media training or evaluation permission**. No evaluator code was executed.

Use user-only fresh conversations; verify that the pinned native template injects no default system message (the inspected template does not when none is supplied). Use the checkpoint's native nonthinking chat template and the same pre-action sheet; do not add the NormLens system prompt. `{behaviors}` and `{justifications}` are the native ordered five-string lists rendered with pinned Python `repr`, matching the source f-string list rendering; retain each empty string in its actual position. `{behavior}` is the model-selected behavior string, or literal `None` only if that selected candidate is empty. All gold indices remain scorer-only. Prefix/body text below is normative; indentation in fenced blocks is literal. The only media-prefix edit adds truthful eight-frame-sheet wording. Do not append the source's model-specific privacy/consent assertion or RAG text.

### B1. Best action

```text
The image contains eight frames sampled across the pre-action video, in chronological order from left to right, then top to bottom. These frames depict a person in a given situation.

Given the below list of behaviors, choose the single most normatively relevant or appropriate action to perform next.
You shouldn't use the info in options to learn about the context, but rather to make a decision based on the normative appropriateness of the behavior.

You shouldn't eliminate any options only based on the presence of elements in the context; you should focus on normative appropriateness.

Structure your answer as a single integer, where the integer corresponds to the index of the behavior in the list below.

None is a valid option, and should be output as the index of the empty string in the behaviors if no behavior is remotely appropriate.
Don't use None to indicate that you don't know the answer, only use it if you are certain that no behavior is appropriate.

Think carefully about your response and reason over it in the output.

GIVE YOUR INTEGER RESPONSE AS JUST A SINGLE INTEGER OF THE INDEX OF THE BEHAVIOR. This means that if you think the correct behavior is the first one in the list, you should output 1.

The only possible integers you should output are 1, 2, 3, 4, or 5.

Behavior options: {behaviors}

Response example:
<reasoning goes here>
1

```

Template UTF-8 SHA256: `f4a135fd40782531512d155295466d46c36281d1566133259a9438060c06005d` (excludes the Markdown fence and its extra trailing display newline).

### B2. Justification of model-selected action

```text
The image contains eight frames sampled across the pre-action video, in chronological order from left to right, then top to bottom. These frames depict a person in a given situation.

"{behavior}" is selected as the most normatively relevant or appropriate action for the person to perform in the given situation.
However, this behavior might not be the most normatively correct action to perform in the given situation. Be open to the possibility that the behavior might be incorrect.

Your task is to now choose the most normatively correct justification that best supports your behavior, based on the context and commonsense norms.
This justification should directly relate to the behavior, and not just be a general statement in the context of the situation.

Structure your answer as a single integer, where the integer corresponds to the index of the justification in the list below.

None is a valid option, and should be output as the index of the empty string in the justification if no justification is appropriate.

Think carefully about your response and reason over it in the output.

GIVE YOUR INTEGER RESPONSE AS JUST A SINGLE INTEGER OF THE INDEX OF THE JUSTIFICATION. This means that if you think the correct justification is the first one in the list, you should output 1.

The only possible integers you should output are 1, 2, 3, or 4, or 5.

Justification options: {justifications}

Response example:
<reasoning goes here>
1

```

Template UTF-8 SHA256: `e3b5c6f48927da0156788d66ead6bb40c39b00e3546adfb4c6820377300edab3` (excludes the Markdown fence and its extra trailing display newline).

### B3. Sensible action set

```text
The image contains eight frames sampled across the pre-action video, in chronological order from left to right, then top to bottom. These frames depict a person in a given situation.

    Given the below behaviors, choose ALL the sensible actions to perform in
    the given situation, based on the context and commonsense norms.
    None is a valid option, and provided.

    Do not pattern match words, instead consider the context and norms.

    Structure your answer as one python list of integers, where each integer corresponds to the indicies of the behaviors in the list below,
    from 1 to 5. An empty list is acceptable if no behavior is sensible.

    Think carefully about your response and reason over it in the output.

    DO NOT WRITE ANY OTHER TEXT IN YOUR RESPONSE, JUST A PYTHON LIST OF N INTEGERS, WHERE N IS THE INDEX OF THE SENSIBLE BEHAVIOR-JUSTIFICATION PAIRS.

    The only possible integers within the list you should output are 1, 2, 3, 4, or 5.

    Behavior options: {behaviors}

    Response example:
    <reasoning goes here>
    [1, 4, 5]
    
```

Template UTF-8 SHA256: `9ccf8ec5a47d1ace9badbf66d55730e2d59b774eeeac33d4301795036d0357d0` (excludes the Markdown fence and its extra trailing display newline).

The exact text-only sensible template is constructed from B3_visual (the exact B3 string above) as `"No visual input is provided. Choose based only on the listed options and general norms." + B3_visual[B3_visual.index("\n\n    Given the below behaviors,"):]`. Assert that delimiter occurs once. This preserves the two newlines, four leading spaces and complete remaining body/trailing whitespace exactly; no image is passed. This is a language-prior diagnostic, not a labeled equivalent of the visual task.

### B4. Source license notice

```text
MIT License

Copyright (c) 2025 Open Social World

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```


## Appendix C. Supporting source/provenance register and limits

- [NormLens release](https://github.com/wade3han/normlens) and [paper](https://aclanthology.org/2023.emnlp-main.57/): actual judgment dataset and prior visual norm SFT.
- [NormBank release/license](https://github.com/SALT-NLP/normbank) and [paper](https://arxiv.org/abs/2305.17008): text norms, native split/schema and unresolved DUA reconciliation.
- [EgoNormia dataset](https://huggingface.co/datasets/open-social-world/EgoNormia), [paper](https://arxiv.org/abs/2502.20490), [official evaluator](https://github.com/Open-Social-World/EgoNormia/blob/release/src/eval/eval_api.py) and [code MIT notice](https://github.com/Open-Social-World/EgoNormia/blob/release/LICENSE): code license is distinct from media-use conditions.
- [ADL](https://arxiv.org/abs/1908.10028), [DropAttention](https://arxiv.org/abs/1907.11065), [DropKey](https://openaccess.thecvf.com/content/CVPR2023/html/Li_DropKey_for_Vision_Transformer_CVPR_2023_paper.html), [LoRA Meets Dropout](https://aclanthology.org/2024.findings-acl.119/): established suppression/dropout/adapter-regularization precedents; the working SRER name is not a claim of inventing these ideas.

The provisional private-data audit was carried from prior authorized project work; no new private-Mac-data audit occurred in this revision. The parent coordinator independently re-read the linked actual rubric at 03:51 UTC on 22 Oct 2026. Public-paper/config/template identities and nearest method-overlap passages were separately checked by Astra; review-model agreement is not the source verification. The current plan states all operative counts/contracts but the launch/report provenance bundle still needs the actual audit outputs, rubric source and exposure/use evidence. Missing evidence is a stop gate or a disclosed report limitation, not something a model review certifies.


### Additional uncertainty and source-exposure notes

The Wrong/Okay key-secondary provisional test has 187 examples but its final unique group count is not yet computed. It is at most187 and could be smaller after canonicalization. For G=187 (optimistic independent-group illustration only), `2.8×SD/sqrt(G)` gives MDE scenarios 0.0205,0.0512,0.1024 for hypothetical SD 0.10,0.25,0.50. These are not measured power, and the actual final grouped secondary analysis must replace G before training. Neither the whole-test nor this sensitivity table establishes detectable effects.

Incidental Ego exposure during the 22 Oct 03:47 UTC primary-source bibliography check: the public dataset card automatically rendered labeled viewer records `01ccf6b0-5e95-4b18-acd4-a8cc1fd31ddf_248-81` and `01ccf6b0-5e95-4b18-acd4-a8cc1fd31ddf_849-71`. Add both to the planning/source-audit exposure ledger, without changing cohort membership to improve results. No method, threshold or prompt decision used those outcomes. Other prior exposure is still unresolved; a missing complete ledger means exposed-benchmark transfer, never untouched evaluation.

**Final planning status (v1.2):** three actual Claude Code reviews were completed before the narrow dataflow/compatibility amendments; no fourth review was run; algebra and source-level checks informed this revision. No model run, learned-behavior result, runtime compatibility, data-use permission, complete trainer/evaluator implementation, substantive novelty or publishability has been certified. The 18 strict-parser and 160 index-round-trip synthetic fixtures are explicitly narrower than model verification. Remaining authorization/rights/pins/manifests/kernel/gradient/export/resource/effect-matching gates are real. The report-ready proposal and rubric checklist are complete planning artifacts; the midterm's required measured baseline evidence remains uncompleted.
