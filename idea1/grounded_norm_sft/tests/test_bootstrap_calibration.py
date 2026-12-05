import numpy as np
import pytest

from grounded_norm_sft.metrics.bootstrap import cluster_bootstrap
from grounded_norm_sft.metrics.calibration import (CalibrationError, apply_bias, calibrated_rows, fit_bias,
                                                   objective_and_grad)


def test_bootstrap_basic_properties():
    out = cluster_bootstrap([0.5] * 6, ["g1", "g1", "g2", "g3", "g3", "g3"])
    assert out["ci_low"] == pytest.approx(0.5) and out["ci_high"] == pytest.approx(0.5)
    assert out["n_clusters"] == 3 and out["reps"] == 2000 and out["seed"] == 20261021
    assert cluster_bootstrap([], [])["status"] == "N/A"
    assert "warning" in cluster_bootstrap([1.0, 2.0], ["g", "g"])
    with pytest.raises(ValueError):
        cluster_bootstrap([float("nan")], ["g"])


def test_bootstrap_carries_whole_groups_example_weighted():
    vals = [1.0, 1.0, 1.0, 0.0]
    clusters = ["b", "b", "b", "a"]
    out = cluster_bootstrap(vals, clusters, reps=50)
    ids = ["a", "b"]  # sorted cluster ids
    sums, counts = np.array([0.0, 3.0]), np.array([1.0, 3.0])
    draws = np.random.Generator(np.random.PCG64(20261021)).integers(0, 2, size=(50, 2))
    stats = sums[draws].sum(1) / counts[draws].sum(1)
    lo, hi = np.percentile(stats, [2.5, 97.5], method="linear")
    assert (out["ci_low"], out["ci_high"]) == (pytest.approx(lo), pytest.approx(hi))
    assert set(np.round(stats, 6)) <= {0.0, 0.75, 1.0}  # never splits a group
    assert out["point"] == pytest.approx(0.75)
    assert ids == sorted(set(clusters))
    # determinism and order-independence of input
    assert cluster_bootstrap(vals[::-1], clusters[::-1], reps=50)["ci_low"] == out["ci_low"]


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    true_b = np.array([0.6, -0.2, -0.4])
    t = z + true_b
    q = np.exp(t) / np.exp(t).sum(1, keepdims=True)
    return logp, q


def test_analytic_gradient_matches_finite_differences():
    logp, q = _data(30)
    x = np.array([0.3, -0.7])
    _, g = objective_and_grad(x, logp, q)
    eps = 1e-5
    fd = [(objective_and_grad(x + e, logp, q)[0] - objective_and_grad(x - e, logp, q)[0]) / (2 * eps)
          for e in (np.array([eps, 0]), np.array([0, eps]))]
    np.testing.assert_allclose(g, fd, atol=1e-8, rtol=1e-6)


def test_fit_converges_sum_zero_and_beats_neighbors():
    pytest.importorskip("scipy")
    logp, q = _data()
    fit = fit_bias(logp, q)
    assert fit["converged"] and fit["grad_inf_norm"] <= 1e-8
    assert sum(fit["bias"]) == pytest.approx(0.0, abs=1e-12)
    f0 = fit["objective"]
    for d in ([1e-3, 0], [0, 1e-3], [-1e-3, 1e-3]):
        assert objective_and_grad(np.array(fit["params_uv"]) + d, logp, q)[0] > f0
    assert fit["bias"][0] > 0 > fit["bias"][2]  # recovers the sign pattern of the true shift


def test_fit_rejects_bad_input_and_applies():
    pytest.importorskip("scipy")
    with pytest.raises(CalibrationError):
        fit_bias([[0.0, float("nan"), 0.0]], [[1, 0, 0]])
    with pytest.raises(CalibrationError):
        fit_bias([[0.0, 0.0, 0.0]], [[0.5, 0.6, 0]])
    out = apply_bias(np.log([0.2, 0.3, 0.5]), [0.1, 0.0, -0.1])
    assert np.exp(out).sum() == pytest.approx(1.0)
    rows = calibrated_rows([{"example_id": "a", "seed": None, "full_logprobs": [-2.0, -3.0, -1.0]}], [0, 0, 0])
    assert rows[0]["calibrated"] and np.exp(rows[0]["cond_logprobs"]).sum() == pytest.approx(1.0)
    assert "full_logprobs" not in rows[0]


def test_calibration_corruption_fixtures():
    pytest.importorskip("scipy")
    from grounded_norm_sft.metrics.normlens import ScoringError

    logp, q = _data(20)
    bad_q = q.copy()
    bad_q[0] = [1.2, -0.2, 0.0]  # sums to 1 but negative
    with pytest.raises(CalibrationError):
        fit_bias(logp, bad_q)
    nan_q = q.copy()
    nan_q[1, 0] = np.nan
    with pytest.raises(CalibrationError):
        fit_bias(logp, nan_q)
    with pytest.raises(CalibrationError):
        fit_bias(logp + 0.5, q)  # not normalized conditional log-probs
    with pytest.raises(ScoringError):
        calibrated_rows([{"example_id": "a", "seed": None, "full_logprobs": [0.0, 0.0, 0.0]}], [0, 0, 0])
    with pytest.raises(CalibrationError):
        calibrated_rows([{"example_id": "a", "seed": 17, "full_logprobs": [-2.0, -3.0, -1.0]}], [0, 0, 0])
