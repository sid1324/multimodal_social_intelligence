# SRER single-seed review: read-only critique for Codex, round 1

## Bottom line
- **The original seed17 SRER checkpoints are almost certainly unreachable before the deadline.** The configs write every output to PSC `/ocean`. PSC Bridges-2 is in a migration outage expected to last 4–6 weeks (`audit/COMPUTE_ACCESS.md`). I found no `adapter_model.safetensors` anywhere in the local tree.
- **So the realistic plan is to retrain all three arms (B1, H-T, H-R) at seed17 on a ported runtime.** That run is a new realization of the method, not a recovery of the old models. The historical −0.0240 NormLens result stays a separate, already-exposed pilot.
- **The draft's general direction is right.** Its arm priority and its VideoNorms (VN) statistics need correcting, below.

Throughout, **[F]** means I confirmed it in the files and **[A]** means it is an assumption I could not verify.

## Ranked blockers
1. **No compute session [F].** The NCSA Delta login reached the Kerberos/Duo banner and was then denied. Only the user can re-authenticate. Nothing below can start until then.
2. **The hardware gate needs a recorded port [F].** `runtime.model.check_device` demands exactly one 80GB H100, and Seal B checks the digest of the historical runtime pins (`audit/h2_runtime_port_requirements.json`).
   - A100 or H200 runs need an isolated runtime config plus a written hardware-port amendment.
   - They also need real native acceptance on that GPU: operator algebra, gradient and resume fixtures. `fixture_mode` does not count.
   - The H1 A100 acceptance does not validate SRER [F].
3. **The checkpoints cannot be recovered [A, strongly supported].** Retraining in a new runtime means all three arms must be retrained together. Pairing a new H-T with the historical B1 is not a valid comparison.
4. **The deadline may already have passed [F/A].** `COMPUTE_ACCESS.md` records "November 23 05:34 UTC", and today is November 23. Ask before planning 50 hours.
5. **The local caches need semantic checks [F].** Train has 2790/2790 wrapper-file hashes matching, but the internal record check is still outstanding. The dev cache needs the same.
6. **EgoNormia beyond the 400 has unverified provenance [F].** The frozen 400 items form 348 groups, mostly singletons. The join to original Ego4D metadata is unverified, so groups for the full 1853 rest on source-UUID conventions. Media for the remaining 1453 are not shown as verified.

## Facts the draft should absorb
- **Eta [F].** Plan v1.2 says η=.25 was "resolved". Seed17 ran under a separately approved η=.5 amendment (`USER_ETA050_AMENDMENT_APPROVAL_20261023`, triggered by a no-label potency diagnostic). "Faithful" therefore means η=.5, and the amendment should be disclosed.
- **Primary contrast [F].** Plan §10.1 registers Stage 2 primary as **NLL(H-T)−NLL(B1)**. H-T vs H-R is explicitly exploratory "until perturbation-strength differences are addressed". The draft treats the two as near-equal, and it shouldn't.
- **Ego primary [F].** The primary is free-generation sensible-set IoU with a 256-token cap and native prompts. Option rotations are diagnostics and cannot select a model.
- **Checkpoint selection [F].** The rule is the native clean-forward dev NLL at epoch boundaries, inside training. The H1 final-only rule cannot be swapped in.
- **Schedules [F].** They are reconstructed with 261 updates and equal exposure across arms (`h2_schedule_reconstruction.json`).
- **Mechanism control [F].** Plan §10.2 states that training H-Rmatch "is stopped under the present specification". A strength-matched random arm therefore needs a new amendment and is a redesign, not part of a faithful replication.
- **Value attenuation [F].** By `OPERATOR_DISTINCTION.md`, the full-attention branch equals plain value attenuation in real arithmetic. A "simple value-attenuation" control is only informative for the Delta path, where post-normalization mixing differs.
- **Historical audit [F].** All three historical prediction files are referenced by hash. Re-running the 291-example rescore is CPU-only analysis replication, not model replication. Do it first; it costs nothing.

## (1) Smallest credible single-seed matrix
| Arm | Train | NormLens 291 | EgoNormia | VideoNorms |
|---|---|---|---|---|
| B1 (clean) | seed17 retrain | clean + text-only + shuffle | primary cohort | zero-shot |
| H-T | seed17 retrain | same | same | same |
| H-R | seed17 retrain | same | same | same |
| B0 (frozen) | none | optional (historical exists) | **existing 400 outputs if hashed; else descriptive only** | zero-shot (reproduction exists) |

- **Priority if compute runs short:** B1+H-T first (the primary contrast), then H-R.
- **Do not drop H-R silently.** Without it, label the result "utility of this configuration" and make no targeting claim. Plan §10 already pre-commits to that wording.
- **No F-T, D-T, H-Rmatch or extra seeds** at this stage.

What this matrix actually tests: whether this one trained configuration transfers off NormLens. It cannot test whether "SRER generalizes" across training randomness. State that in every table caption.

## (2) Statistical safeguards
- **Write a statistical analysis plan (SAP) before any new H2 output exists.** Hash it into the port amendment. It should fix:
  - endpoints per dataset: NormLens conditional vote NLL, Ego sensible-set IoU, VN native binary metric (accuracy, or NLL if registered);
  - contrast and sign (H-T−B1, negative or higher-is-better made explicit);
  - cohort IDs, and parse-failure handling: IoU=0 and counted, never dropped or replaced;
  - greedy, batch-1 decoding;
  - cluster definition and bootstrap settings (2000+ reps, fixed seed);
  - a smallest effect of interest for each endpoint;
  - the multiplicity rule.
- **Multiplicity: recommend fixed-sequence gatekeeping** over the three primary H-T−B1 contrasts, in the order NormLens → Ego (unexposed 1453) → VN.
  - A dataset gets a confirmatory statement only if every earlier one cleared.
  - Everything else is descriptive and unadjusted: H-T−H-R, the Ego exposed-400 split, Wrong/Okay, Impossible, class recalls, shuffle and text-only.
- **Name the scope of inference.** Paired cluster bootstrap conditional on the fixed checkpoints quantifies test-sampling uncertainty only. Training variance is unmeasured.
  - The retrained seed17 and the historical seed17 are two realizations under different kernels. Report their NormLens difference descriptively as a crude stability signal (n=2, not a variance estimate).
- **Power without peeking.** Estimate the paired SD of the per-item IoU difference from existing B0-vs-B1 outputs on the exposed 400 (if B1 Ego outputs exist). That uses no H-T outcomes, and it gives an honest minimum detectable effect for 1453 items before launch.
- **NormLens 291 is a reused test set.** For the new checkpoints it is a direct replication on an already-exposed set. Label it so, and never pool it with the historical estimate.
- **VideoNorms.**
  - The 98 items in 7 groups give 7 clusters. A percentile cluster bootstrap with 7 clusters badly undercovers, so this set is descriptive only. The 369 annotations from the same 7 groups add no independent units, as the draft says.
  - **All 542 is legitimate for zero-shot H2** if three things are verified: (a) no H2 arm saw VN data (the configs list only NormBank and NormLens manifests [F]); (b) no VN outcome chose the H2 prompt, checkpoint or η [needs a check]; (c) the inference unit is the source-clip cluster, with enough clusters [count unknown].
  - The H1 split governs H1 claims only. It is not H2 training leakage.
  - Disclose two exposures: the researchers saw VN base-model outputs, and pretraining exposure is unknown.
- **Banned:** row-level bootstrap on grouped data, post-hoc subset selection, choosing the Ego subset size after seeing outputs, and swapping the primary endpoint.

## (3) Mechanism baselines and publishability gates
- **The minimal mechanism set is outside this faithful replication.** It would need:
  - H-Rmatch, or another registered strength control, which requires a new amendment;
  - a Delta pre-normalization value-attenuation ablation (the only place the operator differs from plain attenuation).
- **Gates for anything beyond a course report:** H-T−B1 clears the smallest effect of interest on NormLens and on at least one unexposed transfer set; H-T beats H-R with comparable logged displacement; the Delta ablation shows the post-normalization construction matters; and multi-seed replication follows.
- **Current status:** `NOVELTY_AUDIT.md` is NO-GO. Close prior art (HWP, DropAttention, DropKey, Dropout Decoding) already undercuts any broad novelty claim.
- **What a single-seed run can support:** "utility evidence for one configuration and checkpoint", or an honest negative. It cannot support a method claim.

## (4) Repo and evaluation issues
- **PSC paths [F].** Every config uses absolute `/ocean/...` paths, roots and Seal B hashes. A port needs remapped paths with re-hashed inputs while the original source snapshot stays byte-identical.
- **Hash semantics [F].** Index `sha256` is a raw wrapper hash, while `record_sha256` is an internal digest. Semantic validation must decode records rather than compare raw files.
- **Native acceptance on the new GPU must include** padding-free batch-1 eval and the single-token A–F boundary under the pinned processor. The plan says to stop on failure.
- **Gradient checkpointing.** Re-verify the immutable per-forward mask metadata under recomputation on the new kernels (plan items 9 and 276).
- **Ego free generation is the dominant evaluation cost.** Measure seconds per item on non-test or dev items with B0 before committing to 1853 × 3 arms.
- **The "max 2h H100 per arm" reservation [F]** excludes evaluation and is not an A100 measurement. Budget A100 training at an unknown multiple and measure 20 updates first.
- **Colab and AWS.** The 29.11 Colab units cover only a few A100 hours [A]. That is evaluation spillover only, and training there would need a separate acceptance. Under the $100 AWS cap, 80GB-class instances are not realistic [A]; use AWS for CPU analysis or small evaluation only.

## (5) 50-hour schedule (wall-clock; gates are hard stops)
| Hours | Work | Gate / fallback |
|---|---|---|
| 0–2 | CPU: re-run the historical 291 rescore from local predictions; write and hash the SAP and port amendment; user re-authenticates NCSA and reports GPU type and balance | No NCSA by hour 4 → **F-A** |
| 2–9 | Isolated runtime; native acceptance on the target GPU (algebra, gradients, resume, memory); semantic cache validation | Fail → one bounded repair (≤3h), then **F-A** |
| 9–12 | 20-update timing per arm; B0 dev throughput for Ego and VN; apply the pre-registered rule for Ego cohort size: full 1453 if projected ≤ budget X, otherwise a hash-ordered prefix fixed now | Total projection > allocation → drop H-R evaluation breadth before dropping the H-R arm |
| 12–30 | Train B1, H-T, H-R in parallel if possible (each with its native dev selection) | Non-finite or health failure → stop that arm and report incomplete; no tuning |
| 30–44 | Evaluate in order: NormLens (all arms, diagnostics) → Ego unexposed → Ego exposed 400 → VN 542 | Overrun → truncate at the registered order boundary; never reorder by results |
| 44–50 | Locked analysis script, report, limitations | — |

- **F-A (no GPU or port failure):** report the historical seed17 NormLens pilot reanalysis only, plus the infrastructure limitation. Make no transfer claim. Curriculum is never substituted.
- **F-B (only two arms trainable):** B1+H-T, labeled "utility without targeting control".
- **Colab** covers evaluation spillover only, after training is done.

## (6) Questions for the user
1. Is "50 hours" wall-clock or GPU-hours, and is the November 23 05:34 UTC deadline still binding?
2. Can you re-authenticate to NCSA now? Which GPUs (A100 40GB/80GB, H200) and how much allocation remain?
3. Is any copy of the seed17 B1, H-T or H-R adapters stored somewhere other than PSC (laptop, Hugging Face, Drive)? Recovery is only worth pursuing if so.
4. Do you accept a ported-runtime retrain as the faithful test, with the historical result reported separately?
5. Were any VideoNorms outputs used to shape prompts or scoring that H2 now uses? How many source-clip clusters are in all 542?
6. Are the remaining 1453 EgoNormia media obtainable and covered by your use attestation?
7. What smallest effect counts as meaningful: NLL in nats, and IoU and accuracy in percentage points?