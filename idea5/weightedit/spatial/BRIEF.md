# Spatial weight-edit test: brief (queued 2026-11-25; runs after the EgoNormia test benchmark)

Question: does a direct, gradient-free weight edit that improves Qwen3-VL-8B's spatial understanding carry over to
social-norm reasoning on EgoNormia? The published weight-space programming work has no answer. Its only spatial
result repairs deliberately damaged tiny VLMs (arXiv 2611.23615), and no paper runs a social benchmark. Prior
project evidence predicts no transfer, or a cost: SAT-LoRA gave EgoNormia joint −8.0 vs. base and −9.0 vs. a
non-spatial LoRA, and published spatial fine-tunes lost up to 12 points.

## Roles
- Fable (max effort) builds the edits only: directions/deltas from spatial training data, a dev sweep on spatial dev
  items, baked checkpoints plus matched controls, then EDITS_SPATIAL.md and a frozen checkpoint list. No EgoNormia
  test items and no final scoring.
- A separate non-Fable agent runs the benchmark and verifies.

## Data (all local or from the HF cache)
- SAT (`array/SAT` on HF; recipe in scripts/lora_pilot/prep_data.py). Edit-train comes from SAT `static`. The spatial
  dev set is drawn from SAT `static`, disjoint from edit-train. Spatial test = 500 SAT val + the 150 real SAT test
  items (circular and first-order scoring), as in the LoRA pilot. Use the same prompt template and the same
  single-letter answer.
- In-domain spatial check: EgoNormia items' spatial facts in output/idea5-midterm/spatial_labels_all.json (n_people,
  facing, hands, nearest_dist). Use only edit-train/dev EgoNormia items (output/idea5-weightedit/splits_weightedit.json)
  for building or selecting edits. Report test-item spatial-fact accuracy at benchmark time.
- Reference numbers (CUDA harness, not directly comparable; re-measure base locally): base SAT val .588, SAT test
  circular .633, EgoNormia joint .605. SAT-LoRA: SAT test circular .687, EgoNormia joint .525.

## Edits (Fable chooses within this)
1. A steering direction for spatial relations (correct minus incorrect spatial answers on SAT edit-train, at the
   answer position), baked into one or two decoder `down_proj`/`o_proj` layers as a rank-1/2 keyed edit. Choose
   layer and scale on SAT dev.
2. A closed-form ridge edit on the vision merger (`visual.merger.linear_fc2`, possibly the deepstack mergers),
   rank ≤ 8, aimed at spatial-relation tokens (GPT-6.2's recipe in research/gpt62.md §2).
3. Optional: the spatial-LoRA weight change, if its adapter exists locally (output/idea5-midterm/lora_pilot/adapters),
   scaled with alpha in {0.5, 1, 1.5}. This gives a gradient-trained spatial reference.
Each edit gets a norm-matched random control and a shuffled-label control with the same dev grid. Selection uses
SAT dev only; EgoNormia is never used to choose a spatial edit.

## Benchmark (non-Fable agent)
For base, each frozen spatial edit and its controls: SAT val 500 + SAT test 150; EgoNormia 200-item test
(joint/action/justification, "None" share, forced choice); EgoNormia test spatial-fact accuracy; a 100-item
general check. Use paired McNemar tests and item-bootstrap CIs. The key 2×2 is SAT Δ vs. EgoNormia Δ for each edit
vs. its control. A positive transfer claim requires SAT Δ > 0 with its CI excluding 0 AND EgoNormia Δ > 0 vs. the
control.

## Disk
Free about 200 GB before starting (checkpoints are 16–29 GB each). Delete or regenerate first-round controls once
their test results are verified.
