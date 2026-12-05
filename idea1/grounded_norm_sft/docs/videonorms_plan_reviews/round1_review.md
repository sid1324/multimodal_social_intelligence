# Independent Plan Review: VideoNorms Omni Port

**Verdict: REVISE.** The plan is unusually careful about leakage and claim discipline. Five issues still need concrete fixes before approval: the uncertainty design, a confound in the primary control, unthresholded gates, two hidden engineering traps, and one logic error in the modality claims. With the fixes below it becomes ready-with-conditions. The remaining conditions are factual prerequisites that cannot be resolved by planning.

---

## 1. Blockers (fix before approval)

**B1. The test set has too few groups for the stated inference.** 33 canonical uploads split 60/15/25 gives roughly 8 test groups. Only about 2–3 of those are Chinese, and the test set may hold only ~10 ZH violations. A 2000-rep percentile cluster bootstrap over ~8 clusters has few distinct resamples, its intervals are anti-conservative, and it is unstable to which groups landed in test. The planned three seeds address training variance but do nothing for this, which is the dominant uncertainty.

*Minimal fix:* Profiling will very likely show training is cheap (see §5). Prespecify now, before any model run, that the primary analysis is **grouped K-fold (K=4 or 5) cross-validation**, so every group appears in test exactly once:
- Dev groups are carved from each fold's training portion.
- All other rules stay fixed.

The single 60/15/25 split remains the fallback if the forecast does not fit. Decide the trigger mechanically from measured seconds per arm, not from results. Whatever is run:
- Report per-group paired contrasts in a table, plus a sign count across groups.
- Stratify the bootstrap by language.
- Label intervals as descriptive.

Prespecify the claim rule. For example, claim "targeted beats random" only if the full-input primary contrast is negative in every completed seed or fold and the group interval excludes 0. Otherwise report "inconclusive." Without a written rule, three seeds and four conditions create a garden of forking paths.

**B2. Targeted vs random confounds location with perturbation magnitude.** Top-25% attention positions will almost surely produce a larger clean-to-perturbed displacement than random positions. A targeted win is therefore equally explained by "stronger regularization" as by "better-placed regularization." The plan disclaims "stronger disruption is more useful" but offers no way to separate the two.

*Minimal fix:* Log per-item clean-vs-perturbed KL for both arms throughout training and report the distributions. State in advance that a targeted win with substantially larger KL supports only "targeted regularization, a stronger perturbation, helped," not a placement-specific claim. Add a magnitude-matched random control (e.g., random support with a larger k or eta calibrated on train to match median targeted KL) to the optional list. This is the control that would license the placement claim.

**B3. Gate 4 has no threshold, so "inert" is decided post hoc.** This matters more than it looks. The intervention zeros visual value contributions:
- only at the final query row,
- at one layer per item,
- at eta = .5.

By mid layers, visual information has already propagated into the text tokens' residual streams, and the final row still reads those through un-intervened values. The perturbation may be near-inert, especially at late round-robin layers. *Minimal fix:*
- Prespecify an inertness threshold, e.g., median clean-vs-perturbed answer KL < 1e-4 on the 16-item probe, or less than X% of items with argmax-relevant shift.
- Prespecify the consequence: stop the intervention path and report the port as inert. Do not move to multi-row or multi-layer variants overnight.
- Report the per-layer displacement profile, since round-robin may spend most updates on layers where nothing happens.

**B4. The no-transcript claim boundary is logically inverted.** Removing audio from the full condition (video + transcript + norm) already measures audio's contribution *beyond* the transcript, given video. The optional no-transcript condition measures transcript beyond audio. Rewrite the sentence:
- Full minus no-audio is the "audio beyond transcript" test.
- Without no-transcript, do not claim the transcript adds information beyond raw audio.

Also note that every removal condition is out-of-distribution for models trained only on full inputs. Penalties mix reliance with distribution shift. That is acceptable for between-method differences of penalties, but it must be stated.

**B5. Launch facts are missing.** The plan correctly refuses to launch without them, but approval cannot be meaningful until they exist:
- deadline and timezone,
- rubric,
- GPU model, count and cap,
- media archive size and download time.

Hour 42 is relative to an unknown deadline.

---

## 2. Can a native Omni port be delivered overnight?

**Mechanically plausible; schedule-wise it is the critical risk.** The Omni Thinker decoder is ordinary Qwen2-style GQA attention, which is simpler than the Gated DeltaNet path. A custom attention forward that computes explicit softmax for one query row at one layer is a few hours of work with the existing native_adapters as a template. The 4–10h window, however, also has to absorb:
- finishing a media audit whose archives have not yet been downloaded,
- processor/version pinning,
- tiny-model tests,
- a real pilot and profiling.

That is realistic only if hours 0–4 go cleanly. Hidden traps the plan does not name:

1. **LoRA target leakage into the audio encoder.** The Whisper-style audio tower has modules named q_proj/k_proj/v_proj. A plain `target_modules=["q_proj",...]` will silently attach adapters to the "frozen" audio encoder. Restrict by regex to `thinker.model.layers.*.self_attn.(q|k|v|o)_proj` and assert the adapted-module list in Gate 3. Load the Thinker only and disable the Talker.
2. **Interleaved, non-contiguous visual positions.** With `use_audio_in_video=True`, Omni interleaves video and audio tokens in roughly 2-second time chunks under TMRoPE. P must come from token IDs after expansion, never from span arithmetic. Add a unit test that P ∩ audio positions = ∅ on a real interleaved sample.
3. **Frame sampling vs TMRoPE timing.** "8 evenly spaced frames" must be passed with correct fps/timestamp metadata, or temporal position IDs misalign with audio. With temporal patch size 2, 8 frames yield only 4 temporal groups. Verify this in the pilot and log it.
4. **Eager attention requirement.** Explicit A at the intervened layer needs an eager path there, while other layers can stay on SDPA. Mixed backends must give identical clean logits within tolerance. Add this to Gate 2.
5. **Different encodings across conditions.** The full condition uses audio-in-video interleaving, while the no-video condition feeds standalone audio. Position encodings differ, not just modality presence. Disclose this.
6. **Checkpoint recomputation.** The per-item layer choice and support must be deterministic functions of (item, epoch), so recomputation reproduces them. Do not rely on mutable hook state.

The 10h stop rule is the right safeguard. Make it binary and checklist-based (Gates 1–5 each pass or fail), and state that the 30% margin is applied *after* measured profiling, not estimated beforehand.

---

## 3. Grouping and leakage

- **Episode-level overlap is the realistic leak.** 346 files come from 33 uploads, and compilation uploads plausibly reuse the same scenes. Exact media hashes will miss re-encodes. Use perceptual video hashes on a few keyframes plus an audio fingerprint per clip, and union near-duplicates across uploads before splitting.
- **Show-level leakage is unavoidable.** With 8 shows, the same characters, sets and dialogue style appear across splits. Say explicitly that results are source-upload-disjoint, not show-disjoint. Consider a leave-one-show-out sensitivity analysis on the English side if folds are cheap.
- **Norm-text shortcut check is incomplete.** Running norm-only on frozen Omni detects shortcuts that already exist in the prior, not shortcuts *learned* by fine-tuning. Evaluate norm-only on all three trained arms. It is inference-only and cheap.
- **Missing prior baseline.** Add a train-prior constant predictor (NLL of the train class prior). Group splits will shift the class prior between train and test, so NLL differences near the prior are not informative.
- **Restrict support computation to training items.** Frozen-base attention supports are needed only for training items. Do not compute them on dev/test at all; this removes a whole audit surface.
- **Language is confounded with show.** Any EN/ZH difference is also a show, culture and annotation-style difference. Limit language-level statements to descriptive reporting.

---

## 4. Method fidelity

The plan is honest that this is a final-row, full-attention-only port without the NormBank auxiliary loss. Require the report to name it as such (e.g., "final-query value-exclusion port") rather than "the method." Three specification gaps:

- **Schedule sharing.** The round-robin layer schedule and random seeds must be identical functions of (item, epoch) across the targeted and random arms. Assert this.
- **Selector row.** Define the selector row and intervention row as the *same* token, the one whose logits predict A/B. "Final prompt row after norm and transcript" is ambiguous if template tokens follow.
- **Very few optimizer updates.** About 325 training rows with accumulation 16 gives ~20 updates per epoch, ~60 total, and 3 warmup steps. Epoch-level dev selection over 3 points is coarse. That is fine, but note that differences between arms may be dominated by which epoch was selected. Report all three epochs' dev NLL per arm.

The midterm gap (H-T .6104 vs H-R .6329, ΔNLL ≈ .022 at one seed) is the best available prior for effect size. Under B1's group counts, an effect of that size is unlikely to be distinguishable from zero. Say so in advance so a null is not over-read.

---

## 5. Feasibility and overnight execution

**Compute is probably not the bottleneck.** Rough estimate:
- Sequences are about 1.5–2.5k tokens (≈375 audio tokens for 15 s, a few hundred to ~1k visual tokens, plus text).
- Each arm is about 1000 steps; hybrid arms need two forwards.
- On a single 40–80 GB GPU, that is likely under an hour per arm.
- Evaluation (4 models × 5–6 conditions × ~135 rows) is minutes.

The real bottlenecks are engineering and **CPU media decoding inside the training loop**. Precompute processor outputs once per clip per condition, hash them, and train from that cache. This also guarantees identical preprocessing across arms. It is also what makes the K-fold fix in B1 affordable.

Runner design is sound. Additions:
- **Disk budget.** Cached pixel/audio features for ~346 clips × several conditions can be large; check it in Gate 5.
- **Final-artifact validation.** Validate every prediction file: row count equals the manifest, and no NaN/inf in A/B logits.
- **One process per GPU.** No dynamic concurrency changes overnight.
- **Queue order.** Run frozen evals first, then seed17 SFT/targeted/random, then all required evals for those three, *before* any extra seed or fold. A complete small result beats a partial large one.

The fallback to the NormLens study is correctly specified and non-substituting. Name it as a separate pre-approved branch with its own compute cap.

---

## 6. Do the controls support the claims?

| Claim | Supported? |
|---|---|
| Targeted beats SFT (full inputs) | Only as "targeted regularization + extra forwards"; compute is not matched |
| Targeted beats random | Only as "this perturbation regime"; placement claim requires B2's magnitude control |
| Changed modality sensitivity | Yes, as an input-sensitivity contrast; not grounding or faithfulness |
| Audio beyond transcript | Yes via no-audio condition (after B4 rewrite) |
| Cultural/language effects | Descriptive only (2–3 ZH test groups) |
| Generalization beyond VideoNorms sources | No (show-overlapping, single benchmark) |

---

## Conditions for ready-with-conditions

1. Prespecify grouped K-fold as the primary analysis if profiling permits, with a mechanical trigger. Add language-stratified group bootstrap, per-group contrast table and a written claim rule.
2. Log per-item perturbation KL; restrict the placement claim; list a magnitude-matched random control as optional.
3. Set a numeric inertness threshold and a stop consequence for Gate 4, and report the per-layer displacement profile.
4. Correct the audio/transcript claim sentence; disclose removal-condition distribution shift.
5. Add gates: LoRA target regex plus an adapted-module assertion; P from token IDs on interleaved sequences; mixed-backend parity; fps/TMRoPE metadata check.
6. Add perceptual near-duplicate grouping; norm-only evaluation on trained arms; train-prior baseline; supports computed on train only.
7. Train from a cached preprocessing layer.
8. Obtain the deadline, rubric, GPU allocation, cap and archive sizes before approval.

## Non-removable uncertainties

- **Sampling uncertainty.** With ~33 upload groups (≈9 ZH) and 46 ZH violations, it stays large under any design. Cultural conclusions will be weak.
- **Episode disjointness** across compilation uploads cannot be fully verified. Show disjointness is impossible.
- **Seed variance** is poorly estimated with at most three seeds.
- **Port feasibility** (media integrity, audio availability, clip timing, processor behavior) is unknown until the archives are decoded. The 10-hour gate may fail through no fault of the method.
- **Signal strength.** Whether final-row single-layer value exclusion carries enough signal to matter is an empirical question. A null may reflect the port, not the principle.
- **Annotation validity.** Evidence fields are noisy, and attention-selected support is a heuristic. No result here establishes grounding or faithful evidence use.
- **Generalization.** Results speak to this backbone, split and objective only, not to transfer of the original Qwen3.5 method.
