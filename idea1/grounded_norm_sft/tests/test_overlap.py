"""Synthetic plan-A2.7 overlap tests (no decoding, no real Ego media or labels)."""

import hashlib
import json

import pytest

from grounded_norm_sft.cli import main
from grounded_norm_sft.constants import EGO_MEDIA_REVISION, EGO_SOURCE_SHA256
from grounded_norm_sft.data import overlap as O
from grounded_norm_sft.hashing import compact_json_bytes
from grounded_norm_sft.io_utils import write_once_json, write_once_jsonl


def h(s):
    return hashlib.sha256(s.encode()).hexdigest()


R = {k: h(k) for k in ("r1", "r2", "r3", "r4", "r5", "r6")}
PH = {"r1": 0x0, "r2": 0xFFFFFFFFFFFFFFFF, "r3": 0x00000000FFFFFFFF, "r4": 0x0F0F0F0F0F0F0F0F,
      "r5": 0x5555555555555555, "r6": 0xAAAAAAAAAAAAAAAA}
NL = [  # (example_id, rgb, group, split); r1+r2 form one transitive component
    ("x1", "r1", "G_train1", "train"), ("x2", "r1", "G_train1", "train"), ("x3", "r2", "G_train1", "train"),
    ("x4", "r3", "G_dev", "dev"), ("x5", "r4", "G_train2", "train"), ("x6", "r5", "G_test", "test"),
    ("x7", "r6", "G_dev2", "dev")]
ANN = {"filename": "final_data.json", "sha256": EGO_SOURCE_SHA256}


def frame(rgb, ph):
    return rgb, f"{ph:016x}"


def filler(k):
    return frame(h(f"fill{k}"), 0x3C3C3C3C3C3C3C3C ^ k)


def ok_entry(i, frames, idx, total):
    return {"id": i, "status": "ok", "download_status": "verified", "decoded_frames": total, "frame_indices": idx,
            "frame_sizes": [[64, 48]] * 8, "frame_rgb_identity": [f[0] for f in frames],
            "frame_phash": [f[1] for f in frames]}


def default_entries():
    e1 = [filler(k) for k in range(8)]
    e1[3] = frame(h("frameA"), 0xF)                                # pHash distance 4 to r1
    return [ok_entry("e1", e1, list(range(8)), 8),
            ok_entry("e2", [frame(R["r3"], 0xFFFFFFFF00000000)] * 8, [0] * 8, 1),   # exact RGB, far pHash
            ok_entry("e3", [frame(h("frameC"), PH["r4"] ^ 0x1F)] * 8, [0] * 8, 1),  # distance 5: no match
            ok_entry("e4", [frame(h("frameD"), PH["r5"])] * 8, [0] * 8, 1),         # test group, distance 0
            {"id": "e5", "status": "decode_failed", "download_status": "verified", "reason": "zero_frames"},
            {"id": "e6", "status": "excluded_download_failed", "download_status": "failed", "reason": "sha"}]


def src(i):
    return h("source-" + i), 1000 + len(i)


def write(path, obj):
    path.write_bytes(json.dumps(obj, sort_keys=True, indent=2).encode())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_chain(d, entries=None, tweak=None):
    tweak = tweak or (lambda stage, obj: None)
    entries = default_entries() if entries is None else entries
    ids = [e["id"] for e in entries]
    d.mkdir(parents=True, exist_ok=True)
    frozen = {"schema": O.FROZEN_SCHEMA, "media_revision": EGO_MEDIA_REVISION, "annotation": ANN, "ids": ids,
              "ids_sha256": hashlib.sha256(compact_json_bytes(ids)).hexdigest(), "counts": {"frozen": len(ids)}}
    tweak("frozen", frozen)
    fsha = write(d / "frozen.json", frozen)
    ref = {"filename": "frozen.json", "file_sha256": fsha, "ids_sha256": frozen["ids_sha256"], "count": len(ids)}
    p_entries = [{"id": i, "path": O.media_path(i), "url": O.media_url(i), "lfs_sha256": src(i)[0],
                  "lfs_size": src(i)[1]} for i in ids]
    plan = {"schema": O.MEDIA_SCHEMA, "kind": "plan", "repo": O.REPO, "media_revision": EGO_MEDIA_REVISION,
            "annotation": ANN, "frozen": ref, "entries": p_entries,
            "total_bytes": sum(p["lfs_size"] for p in p_entries)}
    tweak("plan", plan)
    psha = write(d / "plan.json", plan)
    r_entries = []
    for e in entries:
        sha, size = src(e["id"])
        ok = e["download_status"] == "verified"
        r_entries.append({"id": e["id"], "path": O.media_path(e["id"]), "expected_lfs_sha256": sha,
                          "expected_lfs_size": size, "status": e["download_status"],
                          "observed_sha256": sha if ok else None, "observed_size": size if ok else None})
    receipt = {"schema": O.MEDIA_SCHEMA, "kind": "download_receipt", "repo": O.REPO,
               "media_revision": EGO_MEDIA_REVISION, "annotation": ANN, "plan_sha256": psha, "frozen": ref,
               "counts": {"requested": len(entries), "verified": sum(r["status"] == "verified" for r in r_entries),
                          "failed": sum(r["status"] == "failed" for r in r_entries)},
               "entries": r_entries}
    tweak("receipt", receipt)
    rsha = write(d / "receipt.json", receipt)
    d_entries = []
    for e in entries:
        sha, size = src(e["id"])
        ok = e["download_status"] == "verified"
        d_entries.append({"expected_lfs_sha256": sha, "expected_lfs_size": size,
                          "observed_source_sha256": sha if ok else None,
                          "observed_source_size": size if ok else None, **e})
    counts = {"requested": len(entries), **{s: sum(e["status"] == s for e in entries) for s in O.DECODE_STATUSES}}
    decode = {"schema": O.MEDIA_SCHEMA, "kind": "decode_report", "decode_protocol": O.DECODE_PROTOCOL,
              "media_revision": EGO_MEDIA_REVISION, "annotation": ANN, "receipt_sha256": rsha, "plan_sha256": psha,
              "frozen": ref, "counts": counts, "entries": d_entries,
              "versions": {"python": "3.11.0", "packages": dict(O.PINNED_PACKAGES),
                           "ffmpeg_libraries": dict(O.PINNED_FFMPEG)},
              "pins": {"packages": O.PINNED_PACKAGES, "ffmpeg_libraries": O.PINNED_FFMPEG},
              "geometry": {"frames": 8, "index_rule": O.INDEX_RULE}}
    tweak("decode", decode)
    write(d / "decode.json", decode)
    return {"frozen_path": d / "frozen.json", "plan_path": d / "plan.json", "receipt_path": d / "receipt.json",
            "decode_path": d / "decode.json", "expected_frozen_sha256": fsha, "expected_count": len(ids)}


def make_prepared(d):
    rows = [{"example_id": x, "rgb_sha256": R[r], "phash": f"{PH[r]:016x}", "group_id": g, "split": s,
             "action": f"act {x}", "vote_probs": [1, 0, 0]} for x, r, g, s in NL]
    write_once_jsonl(d / "normlens_examples.jsonl", rows)
    write_once_json(d / "normlens_summary.json", {"status": "PROVISIONAL_PRE_SEAL_A"})
    return d


def run(tmp_path, name="out", chain=None, **kw):
    prepared = tmp_path / "prep"
    if not prepared.exists():
        make_prepared(prepared)
    chain = chain or make_chain(tmp_path / "chain")
    c = dict(chain)
    args = [c.pop(k) for k in ("frozen_path", "plan_path", "receipt_path", "decode_path")]
    return O.run_overlap(prepared, *args, tmp_path / name, **c, **kw)


def read_rows(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line]


def test_matches_exclusion_and_traceability(tmp_path):
    before = (tmp_path / "prep").exists() or make_prepared(tmp_path / "prep")
    original = (tmp_path / "prep" / "normlens_examples.jsonl").read_bytes()
    s = run(tmp_path)
    assert before
    assert s["matches"]["by_reason"] == {"exact_rgb": 8, "phash_hamming": 9}
    assert s["matches"]["groups_by_split"] == {"train": ["G_train1"], "dev": ["G_dev"], "test": ["G_test"]}
    kept = read_rows(tmp_path / "out" / "normlens_examples_post_ego_overlap.jsonl")
    assert [r["example_id"] for r in kept] == ["x5", "x6", "x7"]          # whole component x1-x3 removed
    assert {r["example_id"]: r["split"] for r in kept} == {"x5": "train", "x6": "test", "x7": "dev"}
    assert s["excluded"] == {"groups": 2, "examples": 4} and s["test_overlap_retained_examples"] == 1
    log = read_rows(tmp_path / "out" / "ego_overlap_exclusion_log.jsonl")
    x3 = next(r for r in log if r["example_id"] == "x3")                  # unmatched image, matched group
    assert x3["traced_matches"] == [{"ego_id": "e1", "sheet_position": 3, "frame_index": 3,
                                     "normlens_rgb_sha256": R["r1"], "reason": "phash_hamming", "hamming": 4}]
    x4 = next(r for r in log if r["example_id"] == "x4")
    assert len(x4["traced_matches"]) == 8 and {m["reason"] for m in x4["traced_matches"]} == {"exact_rgb"}
    assert not any(m["ego_id"] == "e3" for m in read_rows(tmp_path / "out" / "ego_overlap_matches.jsonl"))
    assert (tmp_path / "prep" / "normlens_examples.jsonl").read_bytes() == original   # pre-seal manifest untouched
    assert s["counts_before"]["train"]["examples"] == 4 and s["counts_after"]["train"]["examples"] == 1


def test_coverage_ledger_and_incomplete_status(tmp_path):
    s = run(tmp_path)
    assert s["coverage"] == {"requested": 6, "ok": 4, "decode_failed": 1, "excluded_download_failed": 1,
                             "compared": 4, "not_compared": 2, "complete": False}
    assert s["status"] == "POST_EGO_OVERLAP_INCOMPLETE_PRE_SEAL_A"
    ledger = read_rows(tmp_path / "out" / "ego_overlap_coverage_ledger.jsonl")
    assert [r["ego_id"] for r in ledger] == ["e1", "e2", "e3", "e4", "e5", "e6"]
    assert [r["compared"] for r in ledger] == [True] * 4 + [False] * 2
    entries = [e for e in default_entries() if e["status"] == "ok"]
    full = run(tmp_path, "out_full", chain=make_chain(tmp_path / "chain_full", entries))
    assert full["coverage"]["complete"] and full["status"] == "POST_EGO_OVERLAP_COMPLETE_PRE_SEAL_A"


def test_deterministic_outputs(tmp_path):
    chain = make_chain(tmp_path / "chain")
    a, b = run(tmp_path, "a", chain=chain), run(tmp_path, "b", chain=chain)
    assert a["outputs"] == b["outputs"] and a["summary_sha256"] == b["summary_sha256"]
    with pytest.raises(O.OverlapError, match="not empty"):
        run(tmp_path, "a", chain=chain)


def _bad(tmp_path, entries=None, tweak=None, match=None, **kw):
    with pytest.raises(O.OverlapError, match=match):
        run(tmp_path, chain=make_chain(tmp_path / "bad", entries, tweak), **kw)


def test_malformed_chain_rejected(tmp_path):
    def setter(stage, key, value):
        return lambda st, obj: obj.__setitem__(key, value) if st == stage else None

    _bad(tmp_path, tweak=setter("frozen", "ids_sha256", "0" * 64), match="ids_sha256")
    _bad(tmp_path, tweak=setter("frozen", "media_revision", "x"), match="frozen manifest")
    _bad(tmp_path, tweak=setter("frozen", "annotation", {"sha256": "0" * 64}), match="annotation")
    _bad(tmp_path, tweak=setter("plan", "kind", "planx"), match="media plan")
    _bad(tmp_path, tweak=setter("receipt", "plan_sha256", "0" * 64), match="download receipt")
    _bad(tmp_path, tweak=setter("decode", "receipt_sha256", "0" * 64), match="decode report")
    _bad(tmp_path, tweak=setter("decode", "decode_protocol", "egonormia_a5_sheet/v1"), match="decode report")
    _bad(tmp_path, tweak=setter("decode", "counts", {"requested": 6}), match="counts")
    reordered = default_entries()
    reordered[0], reordered[1] = reordered[1], reordered[0]
    _bad(tmp_path, tweak=lambda st, o: o.__setitem__("entries", reordered) if st == "decode" else None,
         match="frozen order")
    _bad(tmp_path, tweak=lambda st, o: o["entries"].pop() if st == "decode" else None, match="frozen order")


def test_identity_and_receipt_consistency(tmp_path):
    dup = default_entries()
    dup[1] = {**dup[0]}
    _bad(tmp_path, dup, match="duplicate frozen IDs")
    wrong = default_entries()
    wrong[4] = {**wrong[4], "status": "excluded_download_failed"}   # receipt says verified
    _bad(tmp_path, wrong, match="inconsistent with the download receipt")
    rep = default_entries()
    rep[1]["frame_rgb_identity"] = [R["r3"]] * 7 + [h("other")]      # repeated index, different identity
    _bad(tmp_path, rep, match="repeated frame index")
    short = default_entries()
    short[0]["frame_phash"] = short[0]["frame_phash"][:7]
    _bad(tmp_path, short, match="exactly 8")
    badhex = default_entries()
    badhex[0]["frame_phash"][0] = "xyz"
    _bad(tmp_path, badhex, match="16-hex")
    _bad(tmp_path, match="exactly 8", phash_field="frame_phash_v9")       # explicit field must exist


def _entry_tweak(stage, index, **fields):
    def tweak(st, obj):
        if st == stage:
            obj["entries"][index].update(fields)
    return tweak


def test_per_entry_source_identity_chain(tmp_path):
    bad_sha = "0" * 64
    _bad(tmp_path, tweak=_entry_tweak("plan", 0, path="video/e1/video_next.mp4"), match="pinned pre-action")
    _bad(tmp_path, tweak=_entry_tweak("plan", 0, url="https://example.org/e1.mp4"), match="pinned pre-action")
    _bad(tmp_path, tweak=_entry_tweak("plan", 0, lfs_size=0), match="pinned pre-action")
    _bad(tmp_path, tweak=lambda st, o: o.__setitem__("repo", "other/repo") if st == "plan" else None,
         match="media plan")
    _bad(tmp_path, tweak=lambda st, o: o.__setitem__("total_bytes", 1) if st == "plan" else None, match="total_bytes")
    _bad(tmp_path, tweak=_entry_tweak("receipt", 1, expected_lfs_sha256=bad_sha), match="receipt expected")
    _bad(tmp_path, tweak=_entry_tweak("receipt", 1, observed_size=1), match="verified without matching")
    _bad(tmp_path, tweak=_entry_tweak("receipt", 5, status="skipped"), match="verified or failed")
    _bad(tmp_path, tweak=lambda st, o: o["counts"].__setitem__("verified", 9) if st == "receipt" else None,
         match="receipt counts")
    _bad(tmp_path, tweak=_entry_tweak("decode", 2, expected_lfs_sha256=bad_sha), match="decode expected")
    _bad(tmp_path, tweak=_entry_tweak("decode", 2, observed_source_sha256=bad_sha), match="decoded source identity")
    _bad(tmp_path, tweak=_entry_tweak("decode", 2, observed_source_size=None), match="decoded source identity")


def test_decoder_pins_and_geometry(tmp_path):
    def versions(**pk):
        return lambda st, o: o["versions"]["packages"].update(pk) if st == "decode" else None

    _bad(tmp_path, tweak=versions(pillow={"import": "11.3.0", "distribution": "11.3.0"}), match="v2 pins")
    _bad(tmp_path, tweak=lambda st, o: o["versions"]["ffmpeg_libraries"].update(avcodec="61.0.0")
         if st == "decode" else None, match="v2 pins")
    _bad(tmp_path, tweak=lambda st, o: o.__setitem__("versions", None) if st == "decode" else None,
         match="versions")
    _bad(tmp_path, tweak=lambda st, o: o["pins"].__setitem__("ffmpeg_libraries", {}) if st == "decode" else None,
         match="decode report")
    _bad(tmp_path, tweak=lambda st, o: o["geometry"].__setitem__("frames", 6) if st == "decode" else None,
         match="geometry")


def test_frame_rule_sizes_and_repeats(tmp_path):
    wrong_total = default_entries()
    wrong_total[0]["decoded_frames"] = 9            # indices 0..7 are the rule for T=8, not T=9
    _bad(tmp_path, wrong_total, match="A5 rule")
    no_total = default_entries()
    del no_total[1]["decoded_frames"]
    _bad(tmp_path, no_total, match="A5 rule")
    sorted_not_rule = default_entries()
    sorted_not_rule[0]["frame_indices"] = [0, 1, 2, 3, 4, 5, 6, 8]
    _bad(tmp_path, sorted_not_rule, match="A5 rule")
    for bad_size in ([0, 48], [64], [64.0, 48], [64, True]):
        sizes = default_entries()
        sizes[0]["frame_sizes"] = [[64, 48]] * 7 + [bad_size]
        _bad(tmp_path, sizes, match="positive ints")
    nonadjacent = default_entries()     # T=3: indices [0,0,1,1,1,1,2,2]; positions 2 and 5 share index 1
    nonadjacent[0] = ok_entry("e1", [filler(0)] * 2 + [filler(1)] * 4 + [filler(2)] * 2, [0, 0, 1, 1, 1, 1, 2, 2], 3)
    nonadjacent[0]["frame_rgb_identity"][5] = h("drift")
    _bad(tmp_path, nonadjacent, match="repeated frame index")
    ok3 = default_entries()
    ok3[0] = ok_entry("e1", [filler(0)] * 2 + [filler(1)] * 4 + [filler(2)] * 2, [0, 0, 1, 1, 1, 1, 2, 2], 3)
    assert run(tmp_path, "ok3", chain=make_chain(tmp_path / "ok3chain", ok3))["coverage"]["ok"] == 4


def test_prepared_manifest_guards(tmp_path):
    empty = tmp_path / "empty"
    write_once_jsonl(empty / "normlens_examples.jsonl", [])
    write_once_json(empty / "normlens_summary.json", {"status": "x"})
    with pytest.raises(O.OverlapError, match="empty"):
        O.load_prepared_normlens(empty)
    split = tmp_path / "split"
    rows = [{"example_id": "a", "rgb_sha256": R["r1"], "phash": "0" * 16, "group_id": "G", "split": "train"},
            {"example_id": "b", "rgb_sha256": R["r2"], "phash": "f" * 16, "group_id": "G", "split": "test"}]
    write_once_jsonl(split / "normlens_examples.jsonl", rows)
    write_once_json(split / "normlens_summary.json", {"status": "x"})
    with pytest.raises(O.OverlapError, match="more than one split"):
        O.load_prepared_normlens(split)


def test_tampered_or_count_mismatch(tmp_path):
    chain = make_chain(tmp_path / "chain")
    with pytest.raises(O.OverlapError, match="SHA256"):
        run(tmp_path, chain={**chain, "expected_frozen_sha256": "0" * 64})
    with pytest.raises(O.OverlapError, match="exactly 400"):
        run(tmp_path, "o2", chain={k: v for k, v in chain.items() if k != "expected_count"})
    dup_keys = tmp_path / "chain" / "decode.json"
    dup_keys.write_text(dup_keys.read_text().replace('{\n  "annotation"', '{\n  "kind": "x",\n  "annotation"', 1))
    with pytest.raises(O.OverlapError):
        run(tmp_path, "o3", chain=chain)


def test_cli_uses_pinned_frozen_hash(tmp_path):
    make_prepared(tmp_path / "prep")
    c = make_chain(tmp_path / "chain")
    rc = main(["ego-overlap", "--prepared-dir", str(tmp_path / "prep"), "--frozen", str(c["frozen_path"]),
               "--plan", str(c["plan_path"]), "--receipt", str(c["receipt_path"]),
               "--decode-report", str(c["decode_path"]), "--out", str(tmp_path / "cli")])
    assert rc == 3 and not (tmp_path / "cli").exists()   # synthetic manifest cannot match the accepted SHA256
