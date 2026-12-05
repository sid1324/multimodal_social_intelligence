import math

import numpy as np
import pytest

from grounded_norm_sft.metrics import normlens as M


def lab(q, mode, group="g", agreement="HA"):
    h = -sum(p * math.log(p) for p in q if p > 0) / math.log(3)
    return {"vote_probs": q, "unique_mode": mode, "group_id": group, "agreement_stratum": agreement,
            "normalized_entropy": min(h, 1.0)}


def full_row(i, probs, seed=None, mass=1.0, condition="image"):
    return {"example_id": i, "seed": seed, "condition": condition,
            "full_logprobs": [math.log(p * mass) for p in probs]}


def test_per_example_full_vs_conditional_identity():
    r = M.per_example(full_row("a", [0.2, 0.3, 0.5], mass=0.8), lab([0.5, 0.5, 0.0], None))
    cond = -(0.5 * math.log(0.2) + 0.5 * math.log(0.3))
    assert r["cond_nll"] == pytest.approx(cond)
    assert r["full_nll"] == pytest.approx(cond - math.log(0.8))
    assert r["valid_mass"] == pytest.approx(0.8)
    assert r["brier"] == pytest.approx(0.3 ** 2 + 0.2 ** 2 + 0.5 ** 2)
    assert r["pred"] == 2 and r["gold"] is None


def test_prediction_tie_smallest_class_and_nonfinite_stop():
    r = M.per_example({"example_id": "a", "full_logprobs": [-1.0, -1.0, -2.0]}, lab([1, 0, 0], 0))
    assert r["pred"] == 0
    r = M.per_example({"example_id": "a", "full_logprobs": [-3.0, -1.0, -1.0]}, lab([1, 0, 0], 0))
    assert r["pred"] == 1
    with pytest.raises(M.NonfiniteError):
        M.per_example({"example_id": "a", "full_logprobs": [float("nan"), -1.0, -1.0]}, lab([1, 0, 0], 0))
    with pytest.raises(M.NonfiniteError):
        M.per_example({"example_id": "a", "full_logprobs": [float("-inf"), -1.0, -1.0]}, lab([1, 0, 0], 0))


def test_classification_report_fixed_labels_zero_division():
    rep = M.classification_report([0, 0, 1], [0, 2, 0], (0, 1, 2))
    assert rep["per_class"]["0"] == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "support": 2}
    assert rep["per_class"]["1"]["f1"] == 0.0 and rep["per_class"]["2"]["f1"] == 0.0
    assert rep["macro_f1"] == pytest.approx(0.5 / 3) and rep["accuracy"] == pytest.approx(1 / 3)
    assert rep["missing_in_gold"] == [2] and rep["missing_in_pred"] == [1]
    sub = M.classification_report([0, 0, 1], [0, 2, 0], (0, 1))
    assert sub["macro_f1"] == pytest.approx(0.25)


def test_summary_ties_wo_subset_retains_impossible():
    labels = {"a": lab([1, 0, 0], 0), "b": lab([0, 1, 0], 1), "c": lab([0.5, 0.5, 0], None),
              "d": lab([0, 0, 1], 2, agreement="MA")}
    probs = {"a": [0.2, 0.1, 0.7], "b": [0.1, 0.8, 0.1], "c": [0.4, 0.4, 0.2], "d": [0.1, 0.1, 0.8]}
    rows = [full_row(i, p) for i, p in probs.items()]
    out = M.score_model(rows, labels, sorted(labels))
    s = out["per_seed"]["None"]
    assert s["n"] == 4 and s["n_hard"] == 3 and s["n_tied_omitted"] == 1
    assert s["accuracy"] == pytest.approx(2 / 3)
    assert s["n_wo"] == 2 and s["wo_accuracy"] == 0.5 and s["wo_pred_impossible_rate"] == 0.5
    # Wrong/Okay NLL is original three-class (no renormalization after dropping Impossible)
    assert s["wo_cond_nll"] == pytest.approx((-math.log(0.2) - math.log(0.8)) / 2)
    assert s["wo_f1"] == pytest.approx(0.5)  # class0 f1=0 (predicted Impossible), class1 f1=1
    assert s["cond_nll"] == pytest.approx(np.mean([-math.log(0.2), -math.log(0.8),
                                                   -(0.5 * math.log(0.4) * 2), -math.log(0.8)]))
    assert s["confusion_gold_by_pred"] == [[0, 0, 1], [0, 1, 0], [0, 0, 1]]
    assert set(s["strata"]["agreement"]) == {"HA", "MA"}


def test_incomplete_or_duplicate_rows_stop():
    labels = {"a": lab([1, 0, 0], 0), "b": lab([0, 1, 0], 1)}
    with pytest.raises(M.ScoringError):
        M.score_model([full_row("a", [0.5, 0.25, 0.25])], labels, ["a", "b"])
    with pytest.raises(M.ScoringError):
        M.score_model([full_row("a", [0.5, 0.25, 0.25])] * 2 + [full_row("b", [0.5, 0.25, 0.25])],
                      labels, ["a", "b"])


def test_seed_metrics_averaged_not_probabilities():
    labels = {"a": lab([1, 0, 0], 0)}
    rows = [full_row("a", [0.9, 0.05, 0.05], seed=17), full_row("a", [0.1, 0.45, 0.45], seed=29)]
    out = M.score_model(rows, labels, ["a"])
    assert out["seed_mean"]["cond_nll"] == pytest.approx((-math.log(0.9) - math.log(0.1)) / 2)
    assert out["seed_mean"]["cond_nll"] != pytest.approx(-math.log(0.5))
    assert out["n_seeds"] == 2 and out["seed_sd"]["cond_nll"] is not None


def test_contrast_pairing_and_bootstrap():
    labels = {i: lab([1, 0, 0], 0, group=g) for i, g in (("a", "g1"), ("b", "g1"), ("c", "g2"))}
    a = [full_row(i, [p, (1 - p) / 2, (1 - p) / 2], seed=s) for s, p in ((17, 0.5), (29, 0.25)) for i in labels]
    b = [{"example_id": i, "seed": None, "cond_logprobs": [math.log(0.5), math.log(0.25), math.log(0.25)],
          "calibrated": True} for i in labels]
    c = M.contrast(a, b, labels, sorted(labels), b_frozen=True)
    expected = ((-math.log(0.5) - math.log(0.25)) / 2) - (-math.log(0.5))
    assert c["point"] == pytest.approx(expected)
    assert set(c["per_seed_differences"]) == {"17-None", "29-None"}
    assert c["bootstrap"]["n_clusters"] == 2 and c["label"] == "multi-seed"
    with pytest.raises(M.ScoringError):
        M.contrast(a, b, labels, sorted(labels), metric="full_nll", b_frozen=True)  # B0-cal has no full NLL
    with pytest.raises(M.ScoringError):
        M.contrast(a, b, labels, sorted(labels))  # broadcasting needs an explicit frozen comparator


def test_learned_arm_seed_ids_must_match():
    labels = {i: lab([1, 0, 0], 0, group=i) for i in ("a", "b")}

    def arm(seeds):
        return [full_row(i, [0.5, 0.25, 0.25], seed=s) for s in seeds for i in labels]

    ids = sorted(labels)
    assert M.contrast(arm([17, 29]), arm([17, 29]), labels, ids)["point"] == pytest.approx(0.0)
    for a_seeds, b_seeds in (([17, 29], [17]), ([17, 29], [17, 43]), ([17], [29]), ([17, 29, 43], [17, 29])):
        with pytest.raises(M.ScoringError):
            M.contrast(arm(a_seeds), arm(b_seeds), labels, ids)
    with pytest.raises(M.ScoringError):
        M.contrast(arm([17]), arm([17]), labels, ids, b_frozen=True)  # frozen side must be seed-less
    with pytest.raises(M.ScoringError):
        M.contrast(arm([None]), arm([None]), labels, ids)  # learned arms need actual seed IDs
    with pytest.raises(M.ScoringError):
        M.contrast(arm([None]), arm([None]), labels, ids, b_frozen=True)


def test_corrupt_targets_and_native_mass_rejected():
    row = full_row("a", [0.5, 0.25, 0.25])
    for q in ([float("nan"), 0.5, 0.5], [-0.5, 1.0, 0.5], [0.5, 0.5], [0.4, 0.4, 0.4]):
        with pytest.raises(M.ScoringError):
            M.per_example(row, lab([1, 0, 0], 0) | {"vote_probs": q})
    with pytest.raises(M.ScoringError):
        M.per_example({"example_id": "a", "full_logprobs": [0.0, 0.0, 0.0]}, lab([1, 0, 0], 0))  # mass 3
    with pytest.raises(M.ScoringError):
        M.per_example({"example_id": "a", "full_logprobs": [-0.5, -0.5, -0.5]}, lab([1, 0, 0], 0))
    ok = M.per_example({"example_id": "a", "full_logprobs": [math.log(0.5)] * 2 + [-60.0]}, lab([1, 0, 0], 0))
    assert ok["valid_mass"] == pytest.approx(1.0)
    with pytest.raises(M.ScoringError):
        M.score_model([row], {"a": lab([1, 0, 0], 0)}, ["a", "a"])  # duplicate canonical IDs


def test_entropy_bins():
    assert M.entropy_bin(0.0).startswith("[0.0000,0.3333)")
    assert M.entropy_bin(1 / 3).startswith("[0.3333,0.6667)")
    assert M.entropy_bin(1.0) == "[0.6667,1.0000]"
    with pytest.raises(M.ScoringError):
        M.entropy_bin(1.1)


def test_image_dependence_and_context_strata():
    labels = {"a": lab([1, 0, 0], 0)}
    corr = [full_row("a", [0.5, 0.25, 0.25])]
    shuf = [full_row("a", [0.25, 0.25, 0.5], condition="shuffle")]
    dep = M.image_dependence(corr, shuf, labels, ["a"])
    assert dep["D_mean"] == pytest.approx(math.log(2)) and dep["delta_p_impossible_mean"] == pytest.approx(0.25)
    ex = [{"example_id": "t1", "split": "train", "action_canonical": "x", "rgb_sha256": "r1",
           "vote_probs": [1, 0, 0], "unique_mode": 0},
          {"example_id": "d1", "split": "test", "action_canonical": "x", "rgb_sha256": "r2",
           "vote_probs": [0, 1, 0], "unique_mode": 1},
          {"example_id": "d2", "split": "test", "action_canonical": "x", "rgb_sha256": "r3",
           "vote_probs": [1, 0, 0], "unique_mode": 0},
          {"example_id": "d3", "split": "test", "action_canonical": "y", "rgb_sha256": "r3",
           "vote_probs": [0, 1, 0], "unique_mode": 1}]
    cs = M.context_strata(ex)["test"]
    assert cs["prior_breaking_examples"] == ["d1"]
    assert cs["repeated_action_opposite_wo_actions"] == 1
    assert cs["same_image_different_action_wo_groups"] == 1
