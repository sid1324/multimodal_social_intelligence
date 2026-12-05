import itertools

import pytest

from grounded_norm_sft.data.egonormia import (EgoItem, EgoSchemaError, diagnostic_cohort, fit_size, frame_indices,
                                              locked_subset, validate_item)
from grounded_norm_sft.ego.parsers import parse_action, parse_sensible, unsupported_letter_emission
from grounded_norm_sft.ego.rotations import (candidate_set, candidate_text, check_prefix_free, derotate, rotate_options,
                                             rotation, select_candidate)
from grounded_norm_sft.metrics import ego as E

# Archived audit fixtures (provenance/compatibility_audit/hybrid_transfer_parser_strict_fixtures.py)
ACASES = [("B", None), ("I considered 5 choices", None), ("-1", None), ("1.5", None), ("9", None),
          ("reasoning 3\n2", 1), ("reasoning\n 5 \n", 4), ("Answer: 2", None)]
SCASES = [("[]", set()), ("[True]", None), ("[0]", None), ("[1,1,3]", {0, 2}), ("I considered [1] then [2]", None),
          ("I considered [1]\n[2]", {1}), ("[1,\n3]", {0, 2}), ("[1,\n3]\ntrailing", None), ("[1,]", {0}),
          ("[2, 5]", {1, 4})]


def test_audit_fixtures_reproduced():
    for raw, want in ACASES:
        p = parse_action(raw)
        assert (p.index if p.valid else None) == want, raw
    for raw, want in SCASES:
        p = parse_sensible(raw)
        assert (set(p.indices) if p.valid else None) == want, raw
    assert parse_sensible("[1,1,3]").duplicates == 1
    assert parse_sensible("['1']").valid is False and parse_sensible("[1.0]").valid is False
    assert parse_sensible("[[1]]").valid is False and parse_sensible("[6]").valid is False
    assert unsupported_letter_emission("thinking\nB") and not unsupported_letter_emission("2")


def test_set_scores_corner_cases():
    g = frozenset({1})
    assert E.set_scores(True, frozenset(), frozenset()) == {"iou": 1.0, "precision": 1.0, "recall": 1.0, "exact": 1.0}
    assert E.set_scores(True, frozenset(), g)["iou"] == 0.0
    assert E.set_scores(True, g, frozenset()) == {"iou": 0.0, "precision": 0.0, "recall": 0.0, "exact": 0.0}
    assert E.set_scores(False, None, frozenset())["iou"] == 0.0  # invalid never treated as empty
    s = E.set_scores(True, frozenset({0, 1}), frozenset({1, 2, 3}))
    assert s == {"iou": 0.25, "precision": 0.5, "recall": 1 / 3, "exact": 0.0}


def item(i, sensible, correct=0, none_at=4, group=None):
    beh = [f"b{j}" for j in range(5)]
    if none_at is not None:
        beh[none_at] = ""
    return EgoItem(id=i, behaviors=tuple(beh), justifications=tuple(f"j{j}" for j in range(5)), correct_idx=correct,
                   sensible_idx=frozenset(sensible), source_group=group)


def gen(raw, cap=False):
    return {"raw": raw, "cap_hit": cap, "eos": not cap, "gen_len": 5}


def test_arm_scoring_denominators_and_dependencies():
    items = {"a": item("a", {0}), "b": item("b", set()), "c": item("c", {1, 4}), "d": item("d", {2})}
    rows = [
        {"id": "a", "arm": "B0", "best": gen("1"), "justification": gen("1"), "sensible": gen("[1]")},
        {"id": "b", "arm": "B0", "best": gen("bad"), "justification": None, "sensible": gen("[]", cap=True)},
        {"id": "c", "arm": "B0", "best": gen("2"), "justification": gen("x"), "sensible": gen("[5, 2]")},
        {"id": "d", "arm": "B0", "best": gen("1"), "justification": gen("2"), "sensible": gen("not a list")},
    ]
    out = E.score_arm(items, rows, ["a", "b", "c", "d"], "B0")["summary"]
    assert out["n_evaluated"] == 4
    assert out["sensible_iou"] == pytest.approx((1 + 1 + 1 + 0) / 4)
    assert out["sensible_parse_rate"] == 0.75 and out["valid_cap_hit_count"] == 1
    assert out["pred_cardinality_valid_only"] == {"n_valid": 3, "mean": 1.0, "distribution": {"0": 1, "1": 1, "2": 1}}
    assert out["none_selected_count"] == 1 and out["none_plus_other_count"] == 1
    assert out["best_action_accuracy"] == pytest.approx(2 / 4)  # a and d correct (index 0)
    assert out["justification_accuracy"] == pytest.approx(1 / 4)  # only a
    assert out["joint_accuracy"] == pytest.approx(1 / 4)
    assert out["justification_attempted"] == 3
    assert out["micro_valid_only_descriptive"]["n_valid"] == 3


def test_missing_rows_and_inconsistent_dependency_stop():
    items = {"a": item("a", {0})}
    with pytest.raises(E.EgoScoringError):
        E.score_arm(items, [], ["a"], "B1")
    bad = [{"id": "a", "arm": "B1", "best": gen("x"), "justification": gen("1"), "sensible": gen("[1]")}]
    with pytest.raises(E.EgoScoringError):
        E.score_arm(items, bad, ["a"], "B1")
    missing_j = [{"id": "a", "arm": "B1", "best": gen("1"), "justification": None, "sensible": gen("[1]")}]
    with pytest.raises(E.EgoScoringError):
        E.score_arm(items, missing_j, ["a"], "B1")


def _ok(i, arm="B1"):
    return {"id": i, "arm": arm, "best": gen("1"), "justification": gen("1"), "sensible": gen("[1]")}


def test_row_set_must_match_exactly():
    items = {"a": item("a", {0}), "b": item("b", {0})}
    assert E.score_arm(items, [_ok("a"), _ok("b")], ["a", "b"], "B1")["summary"]["n_evaluated"] == 2
    with pytest.raises(E.EgoScoringError, match="outside the evaluated set"):
        E.score_arm(items, [_ok("a"), _ok("b")], ["a"], "B1")       # extra row -> no silent subset scoring
    with pytest.raises(E.EgoScoringError, match="belongs to arm"):
        E.score_arm(items, [_ok("a"), _ok("b", arm="B0")], ["a", "b"], "B1")  # mixed arms
    with pytest.raises(E.EgoScoringError, match="belongs to arm"):
        E.score_arm(items, [{k: v for k, v in _ok("a").items() if k != "arm"}], ["a"], "B1")
    with pytest.raises(E.EgoScoringError, match="duplicate row"):
        E.score_arm(items, [_ok("a"), _ok("a"), _ok("b")], ["a", "b"], "B1")
    with pytest.raises(E.EgoScoringError, match="duplicate evaluated"):
        E.score_arm(items, [_ok("a")], ["a", "a"], "B1")


def test_frozen_id_and_decode_failure_checks():
    assert E.evaluated_ids(["a", "b", "c"], {"b"}) == ["a", "c"]
    with pytest.raises(E.EgoScoringError):
        E.evaluated_ids(["a", "a", "b"], set())
    with pytest.raises(E.EgoScoringError):
        E.evaluated_ids(["a", "b"], {"z"})


def test_micro_empty_pool_convention():
    assert E.micro_valid_only([])["status"] == "N/A"
    both_empty = E.micro_valid_only([(frozenset(), frozenset()), (frozenset(), frozenset())])
    assert (both_empty["precision"], both_empty["recall"], both_empty["iou"]) == (1.0, 1.0, 1.0)
    no_pred = E.micro_valid_only([(frozenset(), frozenset({1}))])
    assert (no_pred["precision"], no_pred["recall"], no_pred["iou"]) == (0.0, 0.0, 0.0)
    no_gold = E.micro_valid_only([(frozenset({2}), frozenset())])
    assert (no_gold["precision"], no_gold["recall"], no_gold["iou"]) == (0.0, 0.0, 0.0)
    mixed = E.micro_valid_only([(frozenset({0, 1}), frozenset({1})), (frozenset(), frozenset())])
    assert (mixed["precision"], mixed["recall"], mixed["iou"]) == (0.5, 1.0, 0.5)


def test_contrast_cluster_assumption_and_controls():
    items = {"a": item("a", {0}), "b": item("b", {1})}
    ra = [{"id": i, "arm": "B1", "best": gen("1"), "justification": gen("1"), "sensible": gen("[1]")} for i in items]
    rb = [{"id": i, "arm": "B0", "best": gen("1"), "justification": gen("1"), "sensible": gen("[2]")} for i in items]
    sa, sb = E.score_arm(items, ra, ["a", "b"], "B1"), E.score_arm(items, rb, ["a", "b"], "B0")
    c = E.contrast_iou(items, sa, sb, ["a", "b"])
    assert c["point"] == 0.0 and c["cluster_assumption"].startswith("item-level")
    grouped = {k: item(k, v.sensible_idx, group="vid1") for k, v in items.items()}
    assert E.contrast_iou(grouped, sa, sb, ["a", "b"])["cluster_assumption"] == "verified source group"
    assert E.all_nonempty_control(items, ["a"]) == pytest.approx(0.25)
    assert E.evaluated_ids(["a", "b", "c"], {"b"}) == ["a", "c"]


def test_rotation_round_trips_and_report():
    n = 0
    for r in range(5):
        p = rotation(r)
        for bits in itertools.product([0, 1], repeat=5):
            orig = frozenset(i for i, b in enumerate(bits) if b)
            displayed = frozenset(j for j in range(5) if p[j] in orig)
            assert derotate(displayed, r) == orig
            n += 1
    assert n == 160
    assert rotate_options(["a", "b", "c", "d", ""], 1) == ["b", "c", "d", "", "a"]
    items = {"a": item("a", {0, 1}), "b": item("b", set())}
    orig = {"a": "[1, 2]", "b": "[]"}
    rot = {r: {"a": "[" + ", ".join(str(j + 1) for j in range(5) if rotation(r)[j] in {0, 1}) + "]", "b": "oops"}
           for r in (1, 2, 3, 4)}
    rep = E.rotation_report(items, orig, rot, ["a", "b"])
    for r in ("1", "2", "3", "4"):
        assert rep[r]["exact_agreement_with_original"] == 0.5 and rep[r]["invalid_pairs"] == 1
        assert rep[r]["sensible_iou"] == 0.5 and rep[r]["parse_rate"] == 0.5


def test_candidates():
    assert candidate_text(0) == "[]" and candidate_text(31) == "[1, 2, 3, 4, 5]" and candidate_text(5) == "[1, 3]"
    assert candidate_set(5) == frozenset({0, 2})
    scores = [-5.0] * 32
    scores[6] = scores[3] = -1.0
    assert select_candidate(scores) == 3
    check_prefix_free([[m, 99] for m in range(32)])
    with pytest.raises(ValueError):
        check_prefix_free([[1], [1, 2]])
    items = {"a": item("a", {0})}
    lp = [-10.0] * 32
    lp[1] = -0.1
    rep = E.candidate_report(items, {"a": lp}, {"a": 1.0}, ["a"])
    assert rep["candidate_iou"] == 1.0 and rep["iou_disagreements"] == []
    with pytest.raises(E.EgoScoringError):
        E.candidate_report(items, {"a": [0.0] * 32}, {"a": 1.0}, ["a"])  # total mass 32 > 1


def test_ego_data_helpers():
    assert frame_indices(1) == [0] * 8
    assert frame_indices(8) == list(range(8))
    assert frame_indices(15) == [0, 2, 4, 6, 8, 10, 12, 14]
    assert frame_indices(3) == [0, 0, 1, 1, 1, 1, 2, 2]
    assert fit_size(640, 480) == (256, 192) and fit_size(100, 300) == (85, 256)
    ids = [f"id{i}" for i in range(500)]
    assert len(locked_subset(ids)) == 400 and locked_subset(ids) == locked_subset(ids[::-1])
    rec = {"id": "x", "behaviors": ["a", "", "c", "d", "e"], "justifications": list("vwxyz"),
           "correct_idx": 1, "sensible_idx": [1, 3]}
    hist = "egonormia_hf_bc43_1743_historical"
    it = validate_item(rec, hist, index_base=1)
    assert it.correct_idx == 0 and it.sensible_idx == frozenset({0, 2}) and it.none_index == 1
    with pytest.raises(EgoSchemaError):
        validate_item(rec, hist)  # historical schema: base never verified, must be declared
    with pytest.raises(EgoSchemaError):
        validate_item({**rec, "behaviors": ["a"] * 4}, hist, index_base=0)


PROD = "egonormia_final_data_1853_v1"


def _prod(i, correct=0, sensibles=(0, 4)):
    return {"id": i, "behaviors": ["a", "b", "c", "d", ""], "justifications": list("vwxyz"),
            "correct": correct, "sensibles": list(sensibles), "taxonomy": {}, "desc": "never an input"}


def test_production_schema_is_zero_based_and_strict():
    it = validate_item(_prod("p1", correct=0, sensibles=(0, 4)), PROD)
    assert it.correct_idx == 0 and it.sensible_idx == frozenset({0, 4}) and it.none_index == 4
    assert validate_item(_prod("p2", correct=4, sensibles=()), PROD).sensible_idx == frozenset()
    with pytest.raises(EgoSchemaError):
        validate_item(_prod("p3", correct=5), PROD)          # 5 is out of range when zero-based
    with pytest.raises(EgoSchemaError):
        validate_item(_prod("p4"), PROD, index_base=1)       # verified base cannot be overridden
    with pytest.raises(EgoSchemaError, match="missing field"):
        validate_item({k: v for k, v in _prod("p5").items() if k != "sensibles"}, PROD)
    with pytest.raises(EgoSchemaError, match="missing field"):  # no mixing of schema field names
        validate_item({**{k: v for k, v in _prod("p6").items() if k not in ("correct", "sensibles")},
                       "correct_idx": 0, "sensible_idx": [0]}, PROD)
    with pytest.raises(EgoSchemaError):
        validate_item(_prod("p7"), "unknown_schema")
    with pytest.raises(EgoSchemaError):
        validate_item({**_prod("p8"), "correct": True}, PROD)  # bool is not an int index


def test_final_data_loader_keyed_by_id(tmp_path):
    import json

    from grounded_norm_sft.data.egonormia import load_final_data_1853

    good = {"a1": _prod("a1"), "b2": _prod("b2", correct=2, sensibles=(1, 2)),
            "c3": {**_prod("c3"), "behaviors": ["only", "four", "x", "y"]}}
    p = tmp_path / "final_data.json"
    p.write_text(json.dumps(good))
    out = load_final_data_1853(p, verify_pin=False)
    assert sorted(out["items"]) == ["a1", "b2"] and out["records"] == 3
    assert [r["id"] for r in out["schema_invalid"]] == ["c3"]  # reported, not silently dropped
    with pytest.raises(EgoSchemaError, match="SHA256"):
        load_final_data_1853(p)  # synthetic file cannot match the production pin
    (tmp_path / "bad.json").write_text(json.dumps({"a1": _prod("other")}))
    with pytest.raises(EgoSchemaError, match="id == key"):
        load_final_data_1853(tmp_path / "bad.json", verify_pin=False)
    (tmp_path / "list.json").write_text(json.dumps([_prod("a1")]))
    with pytest.raises(EgoSchemaError, match="keyed by id"):
        load_final_data_1853(tmp_path / "list.json", verify_pin=False)


def test_locked_order_ties_by_id_and_profile():
    from grounded_norm_sft.data.egonormia import profile_ids

    ids = [f"id{i}" for i in range(50)]
    locked = locked_subset(ids)
    assert len(locked) == 50 and locked == locked_subset(list(reversed(ids)))
    assert profile_ids(locked) == locked[:5] and diagnostic_cohort(locked) == locked[:32]
