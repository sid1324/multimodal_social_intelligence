# Advisor calls (GPT and Gemini)

Both advisors were asked the same question once, before any edit was built and before any test item was run.
They were given the plan, the dev-split base numbers (joint 0.48, "None" picked in about 15% of answers) and
nothing else: no items, no answer keys, no test results. Each ran from an empty directory.

- Prompt: `output/idea5-weightedit/advisors/prompt_round1.txt`
- GPT (`codex exec -m gpt-6-sol --sandbox read-only --skip-git-repo-check --ephemeral -C <empty dir>`), reply:
  `output/idea5-weightedit/advisors/gpt_round1.txt`
- Gemini (`agy -p ... --model gemini-4-argon-high --output-format json`, cwd = empty dir), reply:
  `output/idea5-weightedit/advisors/gemini_round1.json`

The plan they saw: (A) an abstention direction from train activations, swept on dev by activation steering and
then baked into one MLP `down_proj` as a keyed rank-1 edit, with weight orthogonalization as a variant; (B)
ExPO-style scaling of the one GRPO LoRA delta, alpha in {0.5, 1, 2, 3, 4}; (C) a "correctness" direction;
random-direction and sign-flip controls; forced-choice variant; McNemar and bootstrap.

## What they said

| Topic | GPT (gpt-6-sol) | Gemini (gemini-4-argon-high) |
|---|---|---|
| Method choice | Run A and B, drop C. No other direct-edit method expected to beat B in 5 hours. | Keep A. B has a prompt-format mismatch (trained think-then-JSON, tested direct JSON). Drop C. |
| Why drop C | "Right vs wrong" mixes visual difficulty, option quality and confidence; no reason moving along it makes an answer more correct. | It captures item difficulty/entropy, not a causal "be right" subspace. |
| Replacement for C | None. | A within-item paired contrast: same item with the 5-option prompt minus the 4-option forced-choice prompt, over items where the model picks "None". Also zeroing the top "abstention-routing" attention heads found by direct logit attribution. |
| Extracting A | Separate action-None from justification-None. Balance on the slot that holds "None", not only on the emitted digit. Check the direction on held-out edit-train items. | Extract at both decision slots; pool only if cosine > 0.7. About 12 "None" picks per digit is small for stratified means. |
| Applying A | Steer at each digit position separately. Small, pre-specified layer/scale grid. | Sweep mid layers (14-26). Late layers have already bound the choice to a digit. |
| Additive vs orthogonalization | Prefer a single-layer additive edit. Orthogonalizing every writer has no justification at 36 layers and a higher collateral prior. | Same: prefer localized additive. Orthogonalization only zeroes the component and touches every token. |
| Baking | Largest technical risk. A read-out trained to tell assistant from prompt positions may not give the right magnitude at the two digit positions. Verify the baked model's actual shift and dev predictions against the steered model. | Train the read-out to fire only at the two pre-digit positions, not on all assistant tokens (JSON corruption risk). Ridge shrinks the read-out, so rescale alpha by the measured mean read-out and verify on dev. |
| B | Evaluate in both prompt formats on dev, each against its own base; pick the test format before test. Prioritise alpha 0.5, 1, 2; 3-4 is speculative after 40 steps. Sign flip alone is not a sufficient control for picking the best of several scales. | Expect null, negative at alpha >= 2. Consider restricting the delta to mid-layer MLPs. |
| Dev selection | Freeze the selection rule, not just the checkpoint list. Do not use test to break a dev tie. ~150 correlated configs on 200 items will produce a winner by chance. | Winner's curse of +3-4 pts at n = 200. Select with a smooth criterion (e.g. "None" rate back to the train prior with little distortion of the other options), not raw 0-1 accuracy. |
| Controls | A few random directions are weak unless they go through the same selection. A shuffled-label abstention direction is a better placebo. | An isotropic random vector in 4096-d is nearly a no-op. Use a label-permutation direction, and an inference-only baseline that masks the "None" digit at the output. |
| Falsifiability | Keep the original prompt and mask the "None" digit at decoding for base and edited; a reasoning claim needs a gain that survives this. Report gains/losses on items where base already chose a real option, and how many formerly-"None" answers become jointly correct. | Two-part test: (1) accuracy on the stratum where base did not abstain, and on forced choice; (2) on the abstention stratum, does the edit beat base's second-highest logit? If both <= 0, the edit only suppressed abstention. |
| Collateral | MMBench-200 and a 2k-token perplexity are smoke tests, too small to establish preserved ability. | (float32 handling of the edited matrix.) |
| Prior | A baked: -3 to +3, centred near zero. B at alpha = 1: -2 to +3 in its trained format. | A: +4 to +8 on the standard prompt, null (-1 to +1) on forced choice and against output masking. B: -2 to +2. |

## What I adopted

1. **C is demoted.** The correctness direction stays in the dev sweep as a diagnostic only, with a pre-stated
   bar it must clear to reach test (it must beat the shuffled-label placebo on the smooth criterion and gain
   at least 2 points of dev joint accuracy). Both advisors gave the same reason; I agree with it.
2. **Gemini's paired contrast is added** as a second candidate abstention direction ("pair": 5-option minus
   4-option prompt on the same item), competing with the unpaired one under the same selection rule.
3. **Separate action and justification directions**, each balanced over the slot that holds the "None" option.
   Split-half reliability on edit-train is reported per layer.
4. **Steering is applied only at the two pre-digit positions**, and the baked read-out is trained to fire only
   there (Gemini). The baked scale is renormalised by the measured read-out and the baked model is checked on dev
   by real generation against the steered prediction (both).
5. **Small pre-specified grid** (5 layers x 3 scales per direction) and a **smooth selection criterion**: mean
   dev log-probability of the gold option (action + justification), not raw accuracy. The rule is frozen in
   PREREG.md before the sweep is scored against test.
6. **Additive single-layer edit is the main arm.** Weight orthogonalization is kept only as a secondary variant if
   time allows, because both advisors rated its collateral risk higher.
7. **Controls:** the random direction required by the brief is kept, and a **shuffled-label placebo** direction
   (same extraction code, permuted "picked None" labels, same norm, same baking) is added. An **inference-only
   "None digit masked at decoding" baseline** is added for base and for every edited checkpoint.
8. **Falsifiability analyses** are added to the test report: forced-choice prompt, masked-"None" decoding,
   accuracy on the stratum where base did not abstain, and the conversion rate of base's "None" answers compared
   with base's own second choice.
9. **B:** alpha grid cut to {0.5, 1, 2, 3}; evaluated on dev in the direct format and, on a 100-item dev subset,
   in the think-then-JSON format the LoRA was trained in; the test format for B is fixed in PREREG.md.

## What I did not adopt, and why

- **Attention-head ablation by direct logit attribution (Gemini).** Plausible, but it is a second mechanism to
  build and validate, and the budget does not cover it. Listed as future work.
- **Layer-restricted ExPO (Gemini).** It adds a search dimension on a delta that gave +2 points at full scale.
  More configurations on a 200-item dev split would mostly add selection noise.
- **Dropping the random-direction control (implied by Gemini).** The brief asks for it, so it stays, next to the
  stronger placebo.
- **Treating MMBench-200 + perplexity as proof of preserved ability.** GPT is right that they are smoke tests.
  The README says so rather than claiming more.
