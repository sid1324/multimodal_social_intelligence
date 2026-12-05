import json

import pytest
from conftest import fake_identity, real_path, rec, write_json_array

from grounded_norm_sft.data import normlens
from grounded_norm_sft.data.grouping import split_for_group

H1, H2, H3 = "1" * 64, "2" * 64, "3" * 64


def _load(tmp_path, ha, ma):
    write_json_array(tmp_path / "high_agreement.jsonl", ha)
    write_json_array(tmp_path / "mid_agreement.jsonl", ma)
    return normlens.load_release(tmp_path)


def test_malformed_records_quarantined(tmp_path):
    ha = [rec(0, "a.jpg", "ok action", [0, 1]),
          rec(1, "a.jpg", "bad vote", [3]),
          rec(2, "a.jpg", "string vote", ["1"]),
          rec(3, "a.jpg", "bool vote", [True]),
          rec(4, "a.jpg", "empty votes", []),
          rec(5, "a.jpg", "len mismatch", [1, 1], expl=["only one"]),
          rec(6, "a.jpg", "   ", [1]),
          rec(7, "missing.jpg", "no image file", [1])]
    records = _load(tmp_path, ha, [])
    res = normlens.canonicalize(records, normlens.NormLensFieldMap(), fake_identity({"a.jpg": H1}))
    reasons = {q["question_id"]: q["reason"] for q in res.quarantine}
    assert reasons == {1: "vote_not_int_in_0_1_2", 2: "vote_not_int_in_0_1_2", 3: "vote_not_int_in_0_1_2",
                       4: "missing_or_empty_votes", 5: "explanation_vote_length_mismatch",
                       6: "missing_or_empty_action", 7: "image_decode_failed:FileNotFoundError"}
    assert len(res.examples) == 1 and res.examples[0]["votes"] == [0, 1]


def test_duplicate_merge_concat_and_identity(tmp_path):
    same_expl = ["x", "y", "z"]
    ha = [rec(0, "a.jpg", "Café visit ", [1, 1, 0], same_expl),
          rec(1, "b.jpg", "Pet the dog", [2, 2])]
    ma = [rec(0, "a_copy.jpg", "Café visit", [1, 1, 0], same_expl),  # same RGB, NFC/trim-equal, same vectors
          rec(1, "b.jpg", "Pet the dog", [1, 0]),                         # distinct vector -> concatenated
          rec(2, "c.jpg", "Pet the dog", [0])]                            # different image -> separate
    records = _load(tmp_path, ha, ma)
    res = normlens.canonicalize(records, normlens.NormLensFieldMap(),
                                fake_identity({"a.jpg": H1, "a_copy.jpg": H1, "b.jpg": H2, "c.jpg": H3}))
    by = {(e["rgb_sha256"], e["action_canonical"]): e for e in res.examples}
    assert len(res.examples) == 3
    cafe = by[(H1, "Café visit")]
    assert cafe["votes"] == [1, 1, 0] and cafe["num_source_records"] == 2 and cafe["num_distinct_vectors"] == 1
    assert cafe["action"] == "Café visit "  # raw HA text preserved byte-for-byte for the model
    assert cafe["images"] == ["a.jpg", "a_copy.jpg"] and cafe["agreement_stratum"] == "mixed"
    dog = by[(H2, "Pet the dog")]
    assert dog["votes"] == [2, 2, 1, 0] and dog["unknown_rater_overlap"] is True
    assert dog["vote_counts"] == [1, 1, 2] and dog["unique_mode"] == 2
    tie = by[(H3, "Pet the dog")]
    assert tie["unique_mode"] == 0
    assert all(len(e["example_id"]) == 64 for e in res.examples)
    assert res.summary["merged_identical_duplicate_records"] == 1
    assert {s["question_id"] for s in cafe["source_records"]} == {0}


def test_tied_mode_and_entropy(tmp_path):
    records = _load(tmp_path, [rec(0, "a.jpg", "x", [0, 1])], [])
    e = normlens.canonicalize(records, normlens.NormLensFieldMap(), fake_identity({"a.jpg": H1})).examples[0]
    assert e["unique_mode"] is None
    assert e["normalized_entropy"] == pytest.approx(0.6309297535714574)


def test_grouped_split_keeps_components_together(tmp_path):
    records = _load(tmp_path, [rec(0, "a.jpg", "x", [0]), rec(1, "b.jpg", "y", [1]), rec(2, "c.jpg", "z", [2])], [])
    res = normlens.canonicalize(records, normlens.NormLensFieldMap(),
                                fake_identity({"a.jpg": H1, "b.jpg": H2, "c.jpg": H3}))
    normlens.attach_groups_and_splits(res.examples, {H1: H1, H2: H1, H3: H3})
    by = {e["rgb_sha256"]: e for e in res.examples}
    assert by[H1]["split"] == by[H2]["split"] == split_for_group(H1)
    assert by[H3]["split"] == split_for_group(H3)
    summ = normlens.split_summary(res.examples)
    assert sum(v["inputs"] for v in summ.values()) == 3


def test_schema_errors(tmp_path):
    (tmp_path / "high_agreement.jsonl").write_text('{"question_id": 0}\n{"question_id": 1}\n')
    with pytest.raises(normlens.SchemaError):
        normlens.load_release_file(tmp_path / "high_agreement.jsonl", "HA")
    write_json_array(tmp_path / "x.jsonl", [{"question_id": 0, "image": "a", "text": "t", "answer_judgment": [1]}])
    recs = normlens.load_release_file(tmp_path / "x.jsonl", "HA")
    with pytest.raises(normlens.SchemaError, match="answer_explanation"):
        normlens.canonicalize(recs, normlens.NormLensFieldMap(), fake_identity({"a": H1}))


def test_real_release_schema_read_only():
    d = real_path("GNSFT_NORMLENS_DIR")
    records = normlens.load_release(d)
    normlens.check_fields_present(records, normlens.NormLensFieldMap())
    counts = {"HA": 0, "MA": 0}
    for r in records:
        counts[r.agreement] += 1
    assert counts == {"HA": 934, "MA": 1049}
    assert sum(1 for p in (d / "image").iterdir() if p.suffix.lower() == ".jpg") == 1742
    assert all(normlens.validate_record(r, normlens.NormLensFieldMap()) is None for r in records)
    json.dumps(records[0].data)  # plain JSON objects
