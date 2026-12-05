import math
from collections import Counter

import pytest

from grounded_norm_sft import schedules as S
from grounded_norm_sft.arms import ArmNotExecutable, require_trainable_arm
from grounded_norm_sft.constants import DELTA_LAYERS, FULL_ATTENTION_LAYERS
from grounded_norm_sft.lr_schedule import lr_factor, warmup_steps


def test_accumulation_windows_remainder():
    w = S.accumulation_windows(1394)
    assert len(w) == 87 and w[-1] == 18 and set(w[:-1]) == {16} and sum(w) == 1394
    assert S.accumulation_windows(32) == [16, 16]
    assert S.accumulation_windows(33) == [16, 17]
    assert S.accumulation_windows(15) == [15]
    assert S.accumulation_windows(16) == [16]


def test_intervention_schedule_cycles_and_coverage():
    base = S.intervention_base_entries()
    assert len(base) == 48
    first = S.intervention_schedule(48)
    assert sorted(first) == sorted(base)
    assert S.intervention_schedule(1394)[:48] == first  # persistent stream, prefix-stable
    assert divmod(1394, 48) == (29, 2) and divmod(3 * 1394, 48) == (87, 6)
    layers = Counter(S.site_for_arm(e, "H-T")[0] for e in first)
    assert all(layers[l] == 1 for l in DELTA_LAYERS) and all(layers[l] == 3 for l in FULL_ATTENTION_LAYERS)
    for e in first:
        b, d, _ = e
        assert S.site_for_arm(e, "F-T") == (4 * b + 3, "FA")
        assert S.site_for_arm(e, "D-T") == (4 * b + d, "D")
        assert S.site_for_arm(e, "H-T") == S.site_for_arm(e, "H-R")
    with pytest.raises(ValueError):
        S.site_for_arm(first[0], "B1")


def test_support_selection():
    assert [S.support_k(n) for n in (2, 3, 4, 5, 8, 256)] == [1, 1, 1, 2, 2, 64]
    with pytest.raises(ValueError):
        S.support_k(1)
    assert S.topk_support([0.1, 0.5, 0.5, 0.2, 0.0]) == [1, 2]  # k=2, tie broken by lower index
    assert S.topk_support([1, 1, 1, 1, 1, 1, 1, 1]) == [0, 1]
    with pytest.raises(ValueError):
        S.topk_support([0.1, float("nan"), 0.2])
    r = S.random_support("ex1", 100)
    assert r == sorted(r) and len(r) == 25 and r == S.random_support("ex1", 100)
    assert r != S.random_support("ex2", 100)


def test_potency_cohort_and_schedule():
    ids = [f"d{i}" for i in range(200)]
    cohort = S.potency_cohort(ids)
    assert len(cohort) == 128 and cohort == S.potency_cohort(list(reversed(ids)))
    with pytest.raises(ValueError):
        S.potency_cohort(ids[:63])
    sched = S.potency_schedule(128)
    assert len(sched) == 128 and sorted(sched[:24]) == [(b, d) for b in range(8) for d in range(3)]


def test_training_schedule_shared_across_arms():
    nl = [f"n{i:03d}" for i in range(40)]
    nb = [f"t{i:03d}" for i in range(30)]
    b1 = S.build_training_schedule(nl, nb, 17, 3, "B1")
    ht = S.build_training_schedule(nl, nb, 17, 3, "H-T")
    ft = S.build_training_schedule(nl, nb, 17, 3, "F-T")
    assert b1["window_sizes"] == [16, 24] and b1["total_updates"] == 6 and b1["total_microbatches"] == 120
    for epoch in range(3):
        ids = [r["normlens_id"] for r in b1["rows"] if r["epoch"] == epoch]
        assert sorted(ids) == nl
    draws = [r["normbank_id"] for r in b1["rows"]]
    assert sorted(draws[:30]) == nb and len(set(draws[30:60])) == 30  # no replacement until exhaustion
    for x, y, z in zip(b1["rows"], ht["rows"], ft["rows"]):
        assert x["normlens_id"] == y["normlens_id"] == z["normlens_id"]
        assert x["normbank_id"] == y["normbank_id"]
        assert x["site_layer"] is None and y["site_layer"] is not None
        assert y["base_entry"] == z["base_entry"] and z["site_family"] == "FA"
    other_seed = S.build_training_schedule(nl, nb, 29, 3, "H-T")
    assert [r["base_entry"] for r in other_seed["rows"]] == [r["base_entry"] for r in ht["rows"]]
    assert [r["normlens_id"] for r in other_seed["rows"]] != [r["normlens_id"] for r in ht["rows"]]


def test_lr_schedule():
    t = 261
    w = warmup_steps(t)
    assert w == math.ceil(0.05 * t) == 14
    f = [lr_factor(u, t) for u in range(t)]
    assert f[0] == pytest.approx(1 / w) and f[w - 1] == pytest.approx(1.0) and f[w] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(f[w:], f[w + 1:])) and f[-1] > 0
    with pytest.raises(ValueError):
        lr_factor(t, t)


def test_arm_guard():
    assert require_trainable_arm("B1") == "B1"
    for bad in ("H-Rmatch", "B0", "B0-cal", "nope"):
        with pytest.raises(ArmNotExecutable):
            require_trainable_arm(bad)
