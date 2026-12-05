import json

import pytest
from conftest import real_path

from grounded_norm_sft.data import legacy
from grounded_norm_sft.data.grouping import split_for_group

G1, G2 = "1" * 64, "2" * 64


def _row(gid, action, images, votes, q, mode, split=None, id_="L"):
    return {"id": id_ + gid[:4] + action, "group": gid, "action": action, "images": images,
            "split": split or split_for_group(gid), "q": q, "votes": votes, "mode": mode}


def _cur(gid, action, votes, counts, mode, split=None):
    return {"example_id": "E" + gid[:4] + action, "rgb_sha256": gid, "action_canonical": action, "votes": votes,
            "vote_counts": counts, "unique_mode": mode, **({"split": split} if split else {})}


def test_rgb_identical_and_blocking_cases():
    rows = [_row(G1, "a", ["x.jpg", "x2.jpg"], [1], ["0", "1", "0"], 1), _row(G2, "b", ["y.jpg"], [0], ["1", "0", "0"], 0)]
    ok = legacy.compare_rgb_identities({"x.jpg": G1, "x2.jpg": G1, "y.jpg": G2}, rows, expected_images=2)
    assert ok["status"] == "IDENTICAL"
    changed = legacy.compare_rgb_identities({"x.jpg": G1, "x2.jpg": G1, "y.jpg": "9" * 64}, rows)
    assert changed["status"] == "BLOCKED_RGB_DIFFERENCE" and changed["rgb_mismatched_files"] == ["y.jpg"]
    missing = legacy.compare_rgb_identities({"x.jpg": G1, "x2.jpg": G1}, rows)
    assert missing["status"] == "BLOCKED_RGB_DIFFERENCE" and missing["files_only_in_legacy"] == ["y.jpg"]
    wrong_count = legacy.compare_rgb_identities({"x.jpg": G1, "x2.jpg": G1, "y.jpg": G2}, rows, expected_images=1742)
    assert wrong_count["status"] == "BLOCKED_RGB_DIFFERENCE"


def test_example_comparison_votes_q_mode_and_drift():
    rows = [_row(G1, "a", ["x.jpg"], [1, 1, 2, 0], ["1/4", "1/2", "1/4"], 1),
            _row(G2, "b", ["y.jpg"], [0, 1], ["1/2", "1/2", "0"], None)]
    other = "test" if split_for_group(G1) != "test" else "train"
    cur = [_cur(G1, "a", [0, 1, 1, 2], [1, 2, 1], 1, split=other),
           _cur(G2, "b", [1, 0], [1, 1, 0], None, split=split_for_group(G2))]
    rep = legacy.compare_examples(cur, rows)
    assert rep["status"] == "IDENTICAL_IDENTITIES"  # vote order may differ; drift alone is not blocking
    assert rep["split_drift_count"] == 1 and rep["split_drift"][0]["current_split"] == other
    bad = [_cur(G1, "a", [1, 1, 2, 2], [0, 2, 2], None), _cur(G2, "b", [1, 0], [1, 1, 0], None)]
    rep2 = legacy.compare_examples(bad, rows)
    assert rep2["status"] == "BLOCKED_EXAMPLE_DIFFERENCE"
    assert rep2["vote_multiset_differences"] and rep2["q_differences"] and rep2["mode_differences"]


def test_legacy_split_rule_mismatch_blocks():
    wrong = "dev" if split_for_group(G1) != "dev" else "train"
    rows = [_row(G1, "a", ["x.jpg"], [1], ["0", "1", "0"], 1, split=wrong)]
    rep = legacy.compare_examples([_cur(G1, "a", [1], [0, 1, 0], 1)], rows)
    assert rep["legacy_split_rule_not_reproduced"] and rep["status"] == "BLOCKED_EXAMPLE_DIFFERENCE"


def test_schema_validation(tmp_path):
    p = tmp_path / "legacy.jsonl"
    p.write_text(json.dumps({"id": "x", "group": "zz", "action": "a", "images": ["x"], "split": "dev",
                             "q": ["0", "1", "0"], "votes": [1], "mode": 1}) + "\n")
    with pytest.raises(legacy.LegacySchemaError):
        legacy.load_legacy(p)


def test_real_legacy_manifest_read_only():
    rows = legacy.load_legacy(real_path("GNSFT_LEGACY_MANIFEST"))
    assert len(rows) == 1982
    assert len({r["group"] for r in rows}) == 1742
    # the locked split rule reproduces every provisional exact-RGB assignment
    assert [r["id"] for r in rows if split_for_group(r["group"]) != r["split"]] == []
    counts = {s: sum(r["split"] == s for r in rows) for s in ("train", "dev", "test")}
    assert counts == {"train": 1394, "dev": 297, "test": 291}
