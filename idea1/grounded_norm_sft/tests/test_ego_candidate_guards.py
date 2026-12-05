"""Corruption fixtures for metrics.ego.candidate_report input integrity (plan A5.1 candidate diagnostic)."""

import math

import numpy as np
import pytest

from grounded_norm_sft.data.egonormia import EgoItem
from grounded_norm_sft.ego.rotations import select_candidate
from grounded_norm_sft.metrics import ego as E

INF = float("inf")


def item(i, sensible):
    return EgoItem(id=i, behaviors=("a", "b", "c", "d", ""), justifications=("j",) * 5, correct_idx=0,
                   sensible_idx=frozenset(sensible), source_group=None)


ITEMS = {"a": item("a", {0}), "b": item("b", {1, 2})}


def good(best=1):
    lp = [-10.0] * 32
    lp[best] = -0.1
    return lp


def report(lp_a, **kw):
    args = dict(items=ITEMS, logprobs={"a": lp_a}, native_iou={"a": 1.0}, cohort=["a"])
    args.update(kw)
    return E.candidate_report(**args)


def test_valid_baseline_and_neg_inf_allowed():
    rep = report(good())
    assert rep["candidate_iou"] == 1.0 and rep["iou_disagreements"] == []
    lp = [-INF] * 32
    lp[1] = -0.05                                  # individual -inf = zero probability, one finite remains
    rep = report(lp)
    assert rep["candidate_iou"] == 1.0 and rep["log_mass"]["a"] == pytest.approx(-0.05)


@pytest.mark.parametrize("corrupt", [
    lambda lp: lp.__setitem__(7, INF),             # +inf would win selection and make log_mass inf/nan
    lambda lp: lp.__setitem__(7, float("nan")),
    lambda lp: lp.__setitem__(7, 0.5),             # positive log-prob: probability > 1
    lambda lp: lp.__setitem__(7, True),            # bool is not a log-prob
    lambda lp: lp.__setitem__(7, "−1"),
    lambda lp: lp.__setitem__(7, None),
    lambda lp: lp.pop(),                           # 31 entries
    lambda lp: lp.append(-1.0),                    # 33 entries
])
def test_corrupt_candidate_vectors_rejected(corrupt):
    lp = good()
    corrupt(lp)
    with pytest.raises(E.EgoScoringError):
        report(lp)


def test_all_neg_inf_vector_never_selects_empty_mask():
    lp = [-INF] * 32
    assert select_candidate(lp) == 0               # the raw selector would silently pick "[]"
    with pytest.raises(E.EgoScoringError, match="no finite candidate"):
        report(lp)


def test_pos_inf_no_longer_passes_mass_guard():
    lp = good()
    lp[9] = INF
    assert select_candidate(lp) == 9               # raw selector would choose the corrupt candidate
    with pytest.raises(E.EgoScoringError, match=r"\+inf"):
        report(lp)


def test_mass_and_tie_rules_preserved():
    with pytest.raises(E.EgoScoringError, match="exceeds"):
        report([0.0] * 32)                         # 32 candidates at log-prob 0: mass 32 > 1
    lp = [-INF] * 32
    lp[6] = lp[3] = math.log(0.5)                  # exact tie, total mass exactly 1
    rep = report(lp, items={"a": item("a", {0, 1})})
    assert rep["candidate_iou"] == 1.0             # smallest bitmask 3 = {0,1} wins the tie
    lp = [-INF] * 32
    lp[0] = math.log(0.6)
    lp[1] = math.log(0.4 + 5e-7)                   # total 1 + 5e-7 <= 1 + 1e-6
    report(lp, native_iou={"a": 0.0})
    lp[1] = math.log(0.4 + 5e-6)
    with pytest.raises(E.EgoScoringError, match="exceeds"):
        report(lp, native_iou={"a": 0.0})


@pytest.mark.parametrize("tol", [-1e-6, float("nan"), INF, True, "1e-6", None])
def test_bad_tolerance_rejected(tol):
    with pytest.raises(E.EgoScoringError, match="tolerance"):
        report(good(), tol=tol)


def test_zero_tolerance_allowed():
    report(good(), tol=0.0)


@pytest.mark.parametrize("kw,match", [
    ({"cohort": []}, "empty"),
    ({"cohort": ["a", "a"]}, "unique"),
    ({"cohort": ["a", 3]}, "unique"),
    ({"cohort": ["zz"], "logprobs": {"zz": good()}, "native_iou": {"zz": 1.0}}, "without items"),
    ({"logprobs": {"a": good(), "b": good()}}, "logprobs keys"),       # extra key outside cohort
    ({"native_iou": {}}, "native_iou keys"),                           # missing
    ({"cohort": ["a", "b"], "native_iou": {"a": 1.0, "b": 0.5}}, "logprobs keys"),
])
def test_cohort_must_be_exact(kw, match):
    with pytest.raises(E.EgoScoringError, match=match):
        report(good(), **kw)


@pytest.mark.parametrize("bad", [float("nan"), INF, -0.1, 1.5, True, None, "1.0"])
def test_native_iou_bounded_finite(bad):
    with pytest.raises(E.EgoScoringError, match="native IoU"):
        report(good(), native_iou={"a": bad})


def test_numpy_inputs_accepted_and_disagreement_reported():
    lp = np.full(32, -10.0)
    lp[2] = -0.1                                   # selects {1}; gold {0} -> IoU 0
    rep = E.candidate_report(ITEMS, {"a": lp, "b": np.asarray(good(6))}, {"a": np.float64(1.0), "b": 1.0},
                             ["a", "b"])
    assert rep["iou_disagreements"] == ["a"] and rep["candidate_iou"] == pytest.approx(0.5)
    assert rep["native_iou_same_cohort"] == 1.0 and set(rep["log_mass"]) == {"a", "b"}
