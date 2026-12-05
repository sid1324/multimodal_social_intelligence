import hashlib
import struct

import pytest

from grounded_norm_sft.data.grouping import (component_report, connected_components, image_shuffle_map,
                                             phash_edges, split_for_group)
from grounded_norm_sft.hashing import (compact_json_bytes, git_blob_sha1, rgb_identity_hash, seed64_from_json,
                                       stable_id)
from grounded_norm_sft.io_utils import ImmutableArtifactError, read_jsonl, write_once_jsonl


def test_seed_derivation_matches_plan_bytes():
    raw = b'["intervention_schedule_v1",20261022,0]'
    assert compact_json_bytes(["intervention_schedule_v1", 20261022, 0]) == raw
    assert seed64_from_json(["intervention_schedule_v1", 20261022, 0]) == int.from_bytes(
        hashlib.sha256(raw).digest()[:8], "big")
    assert compact_json_bytes(["x", "é"]) == '["x","é"]'.encode("utf-8")


def test_rgb_identity_and_blob():
    rgb = bytes(range(12))
    assert rgb_identity_hash(2, 2, rgb) == hashlib.sha256(struct.pack(">II", 2, 2) + rgb).hexdigest()
    with pytest.raises(ValueError):
        rgb_identity_hash(2, 3, rgb)
    assert git_blob_sha1(b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert len(stable_id("t", "a")) == 64


def test_split_rule():
    for gid in ("a" * 64, "b" * 64, "0" * 64):
        u = int.from_bytes(hashlib.sha256(("20261021|" + gid).encode()).digest()[:8], "big") / 2 ** 64
        assert split_for_group(gid) == ("train" if u < 0.70 else "dev" if u < 0.85 else "test")


def test_phash_edges_threshold_and_components():
    ph = {"a": 0, "b": 0b1111, "c": 0b1111 | (1 << 40), "d": 0b11111 << 59, "e": (1 << 62) - 1}
    edges = phash_edges(ph)
    pairs = {(x, y) for x, y, _ in edges}
    assert ("a", "b") in pairs and ("b", "c") in pairs  # hamming 4 and 1
    assert ("a", "c") not in pairs  # hamming 5
    group = connected_components(ph, edges)
    assert group["a"] == group["b"] == group["c"] == "a"  # chain merged, smallest id
    assert group["d"] == "d" and group["e"] == "e"
    rep = component_report(group, edges)
    assert rep["num_groups"] == 3 and rep["largest_component"] == {"group_id": "a", "size": 3}


def test_shuffle_map_is_derangement():
    groups = [f"g{i:02d}" for i in range(7)]
    m = image_shuffle_map(groups)
    assert sorted(m) == groups and sorted(m.values()) == groups
    assert all(k != v for k, v in m.items())
    assert m == image_shuffle_map(list(reversed(groups)))
    with pytest.raises(ValueError):
        image_shuffle_map(["only"])


def test_write_once(tmp_path):
    p = tmp_path / "x.jsonl"
    write_once_jsonl(p, [{"a": 1}])
    assert read_jsonl(p, verify=True) == [{"a": 1}]
    with pytest.raises(ImmutableArtifactError):
        write_once_jsonl(p, [{"a": 2}])
    p.write_text('{"a": 3}\n')
    with pytest.raises(ImmutableArtifactError):
        read_jsonl(p, verify=True)
