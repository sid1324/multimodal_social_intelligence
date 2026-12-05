# EgoNormia justification-gold mapping: source receipt

Claim: the gold justification index equals the gold behavior index (`correct`, zero-based), because
the official evaluator uses identity permutations for both lists and indexes both with the same
correct index.

Source: `/Users/siddharthsingh/Documents/Semester 3/Multimodal machine Learning/analysis1_verified/data/egonormia/eval_api.py`
SHA256 `1db0e48516ac5553201f7f8ff79b8ebd46e29717a6fc67c2a3734383da6fb5c7` (computed and supplied by
the manager; the author's file-only tools cannot hash files). The author read lines 150-171 read-only
on 2026-10-22; the lines quoted below were in that read.

```text
154            index_of_corr = correct_col[cnt]
160            random_indices_behaviors = [i for i in range(n)]
161            random_indices_justifications = [i for i in range(n)]
168            correct_behavior = random_indices_behaviors[index_of_corr]
169            correct_justification = random_indices_justifications[index_of_corr]
```

Lines 158-159 (the random permutations) are commented out, so both lists keep their original order
and `correct_justification == correct_behavior == correct`. This matches `metrics/ego.py`, which
scores justifications against `EgoItem.correct_idx`. No scoring logic changed as a result.

Related manager receipt: `tests/test_ego.py` + `tests/test_templates.py` 21 passed. The actual
`load_final_data_1853` run verified the pinned source: 1,853 schema-valid records and 0 exclusions.
The first 400 / first 5 IDs match the parent's independent check. The entire revised suite has not
been reported as rerun.
