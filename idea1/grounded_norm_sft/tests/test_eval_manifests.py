"""Synthetic tests for plan-A4 baseline eval artifacts (no images decoded, no scores)."""

import json

import pytest

from grounded_norm_sft.cli import main
from grounded_norm_sft.data import eval_manifests as EM
from grounded_norm_sft.data.grouping import image_shuffle_map
from grounded_norm_sft.data.normbank import retention_subset
from grounded_norm_sft.hashing import sha256_file
from grounded_norm_sft.io_utils import read_json, write_once_jsonl

A, B, C, D, E, F, T = (ch * 64 for ch in "abcdef0")
PH = {A: 0x0, C: 0xFF, B: 0xFFFFFFFFFFFFFFFF, D: 0x00000000FFFFFFFF, E: 0xFFFF0000FFFF0000,
      F: 0x0000FFFF0000FFFF, T: 0x0F0F0F0F0F0F0F0F}


def nl_row(eid, rgb, group, split, phash=None):
    return {"example_id": eid, "rgb_sha256": rgb, "group_id": group, "split": split, "image": f"{rgb[0]}1.jpg",
            "images": [f"{rgb[0]}1.jpg"], "phash": f"{PH[rgb] if phash is None else phash:016x}",
            "action": f"action {eid}", "vote_probs": [1, 0, 0], "unique_mode": 0}


def nl_rows():
    return [nl_row("x1", A, A, "dev"), nl_row("x2", A, A, "dev"),     # two actions on the representative image
            nl_row("x3", C, A, "dev"),                                 # second image of the same group
            nl_row("x4", B, B, "dev"), nl_row("x5", D, D, "dev"),
            nl_row("y1", E, E, "test"), nl_row("y2", F, F, "test"), nl_row("z1", T, T, "train")]


def nb_rows():
    return ([{"example_id": f"tr{i}", "split": "train"} for i in range(5)]
            + [{"example_id": f"dv{i}", "split": "dev"} for i in range(5)]
            + [{"example_id": f"te{i}", "split": "test"} for i in range(7)])


def manifests(tmp_path, nl=None, nb=None, tag="m"):
    d = tmp_path / tag
    write_once_jsonl(d / "nl.jsonl", nl_rows() if nl is None else nl)
    write_once_jsonl(d / "nb.jsonl", nb_rows() if nb is None else nb)
    return d / "nl.jsonl", sha256_file(d / "nl.jsonl"), d / "nb.jsonl", sha256_file(d / "nb.jsonl")


def build(tmp_path, out="out", **kw):
    paths = manifests(tmp_path, **kw)
    return EM.build_eval_manifests(*paths, tmp_path / out), paths


def test_shuffle_map_uses_locked_rule_and_representative(tmp_path):
    s, (nl_path, *_ ) = build(tmp_path)
    original = nl_path.read_bytes()
    dev = read_json(tmp_path / "out" / "shuffle_map_dev.json", verify=True)
    assert set(dev) == {"x1", "x2", "x3", "x4", "x5"}                  # exact split coverage
    gm = image_shuffle_map([A, B, D], 20261022)
    assert read_json(tmp_path / "out" / "shuffle_group_map_dev.json", verify=True) == gm
    rep_file = {A: "a1.jpg", B: "b1.jpg", D: "d1.jpg"}                 # group A's representative is a1, not c1
    group_of = {"x1": A, "x2": A, "x3": A, "x4": B, "x5": D}
    for eid, g in group_of.items():
        assert dev[eid] == {"image": rep_file[gm[g]], "rgb_sha256": gm[g]}
    assert dev["x1"] == dev["x2"] == dev["x3"]                         # all actions/images of a group share a donor
    test = read_json(tmp_path / "out" / "shuffle_map_test.json", verify=True)
    assert test == {"y1": {"image": "f1.jpg", "rgb_sha256": F}, "y2": {"image": "e1.jpg", "rgb_sha256": E}}
    assert s["counts"]["dev"] == {"examples": 5, "groups": 3} and s["status"] == "BASELINE_EVAL_ARTIFACTS_PRE_SEAL_A"
    assert nl_path.read_bytes() == original


def test_deterministic_and_input_order_independent(tmp_path):
    a, _ = build(tmp_path, "a", tag="m1")
    b, _ = build(tmp_path, "b", tag="m2")
    assert a["outputs"] == b["outputs"]
    c, _ = build(tmp_path, "c", tag="m3", nl=list(reversed(nl_rows())), nb=list(reversed(nb_rows())))
    assert c["outputs"] == a["outputs"]                                # mapping/retention bytes identical
    with pytest.raises(EM.EvalManifestError, match="not empty"):
        EM.build_eval_manifests(*manifests(tmp_path, tag="m4"), tmp_path / "a")


def test_retention_is_official_test_only(tmp_path):
    build(tmp_path)
    ret = read_json(tmp_path / "out" / "normbank_retention_ids.json", verify=True)
    assert ret["ids"] == retention_subset(nb_rows()) and ret["count"] == 7
    assert all(i.startswith("te") for i in ret["ids"])


def test_refusals(tmp_path):
    one_test_group = [r for r in nl_rows() if r["example_id"] != "y2"]
    with pytest.raises(EM.EvalManifestError, match="at least two groups"):
        build(tmp_path, tag="g1", nl=one_test_group)
    cross = nl_rows() + [nl_row("x9", B, B, "test")]
    with pytest.raises(EM.EvalManifestError, match="more than one split"):
        build(tmp_path, tag="g2", nl=cross)
    no_rep = [r for r in nl_rows() if r["rgb_sha256"] != A]
    with pytest.raises(EM.EvalManifestError, match="representative"):
        build(tmp_path, tag="g3", nl=no_rep)
    near = [nl_row(r["example_id"], r["rgb_sha256"], r["group_id"], r["split"], 0x1 if r["rgb_sha256"] == D else None)
            for r in nl_rows()]
    with pytest.raises(EM.EvalManifestError, match="near-duplicate"):
        build(tmp_path, tag="g4", nl=near)
    dup = nl_rows() + [nl_row("x1", B, B, "dev")]
    with pytest.raises(EM.EvalManifestError, match="unique"):
        build(tmp_path, tag="g5", nl=dup)


def test_hash_and_sidecar_checks(tmp_path):
    nl, nl_sha, nb, nb_sha = manifests(tmp_path)
    with pytest.raises(EM.EvalManifestError, match="expected"):
        EM.build_eval_manifests(nl, "0" * 64, nb, nb_sha, tmp_path / "o1")
    nl.write_text(nl.read_text() + json.dumps(nl_row("x8", B, B, "dev")) + "\n")   # tamper after sidecar
    with pytest.raises(EM.EvalManifestError, match="sidecar"):
        EM.build_eval_manifests(nl, sha256_file(nl), nb, nb_sha, tmp_path / "o2")
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()


def test_cli(tmp_path):
    nl, nl_sha, nb, nb_sha = manifests(tmp_path)
    args = ["build-eval-manifests", "--normlens-manifest", str(nl), "--normlens-sha256", nl_sha,
            "--normbank-manifest", str(nb), "--normbank-sha256", nb_sha]
    assert main(args + ["--out", str(tmp_path / "cli")]) == 0
    assert main(args[:4] + ["0" * 64] + args[5:] + ["--out", str(tmp_path / "cli2")]) == 3
