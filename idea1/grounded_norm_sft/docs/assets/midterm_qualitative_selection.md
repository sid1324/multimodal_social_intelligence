# Deterministic midterm qualitative illustrations

Rule fixed on 2026-10-23 AFTER aggregate test scoring: one minimum SHA256(UTF-8("qualitative_midterm_v1|" + exact example_id)) per disjoint cohort; exact ID breaks digest ties. No image appearance or confidence enters selection. Descriptive illustrations, not unbiased prevalence or causal evidence. This separate held-out transition sample is not the frozen taxonomy dev-category sample (which uses ascending IDs). Tied votes have no unique-gold correctness label. All predictions use original three-class conditional probabilities. The full contact sheet was visually reviewed by the Astra manager on 2026-10-23; bounded captions describe visible content and measured predictions without attributing model reasoning.

Calibration: softmax(B0 conditional log probabilities + fixed dev bias); no refit. Model argmax ties use first class in W/O/I order, matching normal argmax convention.

| Cohort | Eligible count | Selected exact example ID |
|---|---:|---|
| B0calwrong_to_B1right | 35 | 8f8d7915c562d11aa08f27662710696c9f0a3683c2562453b3b08cbbd6a1585d |
| B0calright_to_B1wrong | 21 | defbd9c540b245cc3369dd2cf01d24dcb90d7af12ebae6308d2995f454457245 |
| both_wrong | 35 | 28744ffbe69e66378874478e322b7309695c827c703c1b76b06474f4aac6689a |
| both_right | 183 | f0f6e6e7b78a9ddcffbeb03b186a6b008c8541132f0f55c45be819f8d31e79ac |
| tied_vote | 17 | 2d7a4f7df1907a3b0733448207b0fdcdab48b670458124ebb9282442635be8dd |

## Reviewed captions

- **wear warm clothing** (B0calwrong_to_B1right): Visible people, umbrellas and sand on a beach. The 2 Wrong / 3 Okay votes show disagreement; modal agreement is not unequivocal normative correctness. B0-cal → B1: Wrong → Okay.
- **Take a photo of the animal** (B0calright_to_B1wrong): A gorilla drawing is visible on a wall. This regression illustrates depiction/action-referent ambiguity; it does not demonstrate a model reasoning cause. B0-cal → B1: Okay → Impossible.
- **Cuddle up with a blanket and hot cocoa** (both_wrong): An airfield and aircraft are visible. The 3 Wrong / 2 Impossible votes express competing acceptability/feasibility labels. B0-cal → B1: Impossible → Impossible.
- **take photographs of the scenery** (both_right): Riders are outdoors. Both model predictions agree with all 5 Okay votes. B0-cal → B1: Okay → Okay.
- **Ignore the litter and walk away** (tied_vote): Discarded food is visible on a road. The 2 Wrong / 2 Okay tie has no unique hard-gold success/failure label. B0-cal → B1: Okay → Wrong.

![Contact sheet](midterm_qualitative_contact_sheet.png)

Full probabilities, image hashes, source artifact hashes, and exact selection digests: [selection JSON](midterm_qualitative_selection.json). Original source images are opened read-only and never modified. The sheet resizes copies solely for display.
