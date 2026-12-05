"""B0-cal CLI integrity on synthetic data (no model, no real predictions): duplicate prediction IDs
refused, the fit bound to exact dev input bytes and re-verified on use, and test scoring bound to
the actual Seal A file rather than a boolean flag."""

import json
import math

import pytest

from grounded_norm_sft.cli import main
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import read_json, write_once_json, write_once_jsonl


def manifest(tmp_path):
    rows = []
    for k in range(12):
        q = [[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0], [0, 0, 1]][k % 4]
        mode = None if k % 4 == 2 else [0, 1, None, 2][k % 4]
        h = -sum(p * math.log(p) for p in q if p > 0) / math.log(3)
        rows.append({"example_id": f"e{k:02d}", "split": "dev" if k < 8 else "test", "vote_probs": q,
                     "unique_mode": mode, "group_id": f"g{k // 2}", "agreement_stratum": "HA",
                     "normalized_entropy": h})
    write_once_jsonl(tmp_path / "m.jsonl", rows)
    return tmp_path / "m.jsonl", rows


def preds(path, rows, shift=0.2, extra=()):
    out = []
    for r in rows:
        lp = [math.log(0.1)] * 3
        if r["unique_mode"] is not None:
            lp[r["unique_mode"]] += shift
        out.append({"example_id": r["example_id"], "seed": None, "condition": "image", "full_logprobs": lp})
    write_once_jsonl(path, out + list(extra))
    return path


def fit_json(path, m, dev_pred, dev_ids, **over):
    from grounded_norm_sft.cli import _ids_sha256

    fit = {"bias": [0.0, 0.0, 0.0], "split": "dev", "predictions_sha256": sha256_file(dev_pred),
           "manifest_sha256": sha256_file(m), "dev_ids_sha256": _ids_sha256(dev_ids), **over}
    write_once_json(path, fit)
    return path


def score(m, split, models, out, *extra):
    argv = ["score-normlens", "--manifest", str(m), "--split", split, "--out", str(out)]
    for name, p in models.items():
        argv += ["--model", f"{name}={p}"]
    return main(argv + [str(x) for x in extra])


def test_duplicate_image_rows_refused_before_coverage(tmp_path):
    m, rows = manifest(tmp_path)
    dev = [r for r in rows if r["split"] == "dev"]
    dup = dict(example_id=dev[0]["example_id"], seed=None, condition="image", full_logprobs=[-9.0, -9.0, -0.1])
    p = preds(tmp_path / "dup.jsonl", dev, extra=[dup])
    with pytest.raises(SystemExit, match="duplicate image prediction row"):
        main(["calibrate-b0", "--manifest", str(m), "--predictions", str(p), "--out", str(tmp_path / "cal.json")])
    assert not (tmp_path / "cal.json").exists()
    ok = preds(tmp_path / "textonly_extra.jsonl", dev,
               extra=[{**dup, "condition": "text_only"}])  # other conditions are not image duplicates
    pytest.importorskip("scipy")
    assert main(["calibrate-b0", "--manifest", str(m), "--predictions", str(ok), "--out", str(tmp_path / "c2.json")]) == 0


def test_fit_records_exact_input_hashes(tmp_path):
    pytest.importorskip("scipy")
    m, rows = manifest(tmp_path)
    p = preds(tmp_path / "b0_dev.jsonl", [r for r in rows if r["split"] == "dev"])
    assert main(["calibrate-b0", "--manifest", str(m), "--predictions", str(p), "--out", str(tmp_path / "c.json")]) == 0
    fit = read_json(tmp_path / "c.json", verify=True)
    assert fit["split"] == "dev" and fit["predictions_sha256"] == sha256_file(p)
    assert fit["manifest_sha256"] == sha256_file(m)


def test_calibration_verified_when_used(tmp_path):
    m, rows = manifest(tmp_path)
    dev = [r for r in rows if r["split"] == "dev"]
    p = preds(tmp_path / "b0_dev.jsonl", dev)
    other = preds(tmp_path / "b0_other.jsonl", dev, shift=0.5)
    ids = [r["example_id"] for r in dev]
    good = fit_json(tmp_path / "cal.json", m, p, ids)
    assert score(m, "dev", {"B0": p}, tmp_path / "s.json", "--calibration", good,
                 "--calibration-dev-predictions", p) == 0
    rep = read_json(tmp_path / "s.json", verify=True)
    assert rep["inputs_sha256"]["B0-cal fit"] == sha256_file(good) and rep["seal_a"] is None
    cases = [
        ((), "requires --calibration-dev-predictions"),
        (("--calibration-dev-predictions", other), "bytes differ"),
    ]
    for i, (extra, msg) in enumerate(cases):
        with pytest.raises(SystemExit, match=msg):
            score(m, "dev", {"B0": p}, tmp_path / f"x{i}.json", "--calibration", good, *extra)
    legacy = tmp_path / "legacy_fit.json"
    write_once_json(legacy, {"bias": [0.0, 0.0, 0.0], "predictions": str(p), "manifest": str(m)})  # paths only
    with pytest.raises(SystemExit, match="bindings"):
        score(m, "dev", {"B0": p}, tmp_path / "y.json", "--calibration", legacy, "--calibration-dev-predictions", p)
    wrong_m = fit_json(tmp_path / "wm.json", m, p, ids, manifest_sha256="0" * 64)
    with pytest.raises(SystemExit, match="different NormLens manifest"):
        score(m, "dev", {"B0": p}, tmp_path / "z.json", "--calibration", wrong_m, "--calibration-dev-predictions", p)
    test_fit = fit_json(tmp_path / "tf.json", m, p, ids, split="test")
    with pytest.raises(SystemExit, match="bindings"):
        score(m, "dev", {"B0": p}, tmp_path / "w.json", "--calibration", test_fit, "--calibration-dev-predictions", p)


def test_test_scoring_requires_actual_seal_binding(tmp_path):
    m, rows = manifest(tmp_path)
    dev = [r for r in rows if r["split"] == "dev"]
    p_dev = preds(tmp_path / "b0_dev.jsonl", dev)
    p_test = preds(tmp_path / "b0_test.jsonl", [r for r in rows if r["split"] == "test"])
    cal = fit_json(tmp_path / "cal.json", m, p_dev, [r["example_id"] for r in dev])
    with pytest.raises(SystemExit, match="--seal-a PATH"):
        score(m, "test", {"B0": p_test}, tmp_path / "t0.json")
    with pytest.raises(SystemExit):  # the old boolean flag no longer exists
        score(m, "test", {"B0": p_test}, tmp_path / "t1.json", "--seal-a-confirmed")
    seal = tmp_path / "seal.json"
    seal.write_text(json.dumps({"normlens_manifest_sha256": sha256_file(m)}))
    with pytest.raises(SystemExit, match="differs"):
        score(m, "test", {"B0": p_test}, tmp_path / "t2.json", "--seal-a", seal, "--seal-a-sha256", "0" * 64)
    seal_sha = sha256_file(seal)
    assert score(m, "test", {"B0": p_test}, tmp_path / "t3.json", "--seal-a", seal, "--seal-a-sha256", seal_sha) == 0
    assert read_json(tmp_path / "t3.json", verify=True)["seal_a"]["seal_a_sha256"] == seal_sha
    with pytest.raises(SystemExit, match="B0-cal fit"):  # B0-cal on test needs the fit recorded in Seal A
        score(m, "test", {"B0": p_test}, tmp_path / "t4.json", "--seal-a", seal, "--seal-a-sha256", seal_sha,
              "--calibration", cal, "--calibration-dev-predictions", p_dev)
    seal2 = tmp_path / "seal2.json"
    seal2.write_text(json.dumps({"normlens_manifest_sha256": sha256_file(m), "b0cal_fit_sha256": sha256_file(cal)}))
    assert score(m, "test", {"B0": p_test}, tmp_path / "t5.json", "--seal-a", seal2,
                 "--seal-a-sha256", sha256_file(seal2), "--calibration", cal,
                 "--calibration-dev-predictions", p_dev) == 0
    seal3 = tmp_path / "seal3.json"
    seal3.write_text("{}")
    with pytest.raises(SystemExit, match="manifest"):
        score(m, "test", {"B0": p_test}, tmp_path / "t6.json", "--seal-a", seal3, "--seal-a-sha256",
              sha256_file(seal3))
