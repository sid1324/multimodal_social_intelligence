import json
import math
from fractions import Fraction

import pytest
from conftest import rec, write_json_array

from grounded_norm_sft.cli import main
from grounded_norm_sft.data.grouping import split_for_group
from grounded_norm_sft.io_utils import read_json, write_once_jsonl


def test_verify_templates_and_status(capsys):
    assert main(["verify-templates"]) == 0
    assert main(["status"]) == 0


def test_hrmatch_schedule_refused(tmp_path):
    rc = main(["build-schedule", "--normlens-manifest", "x", "--normbank-manifest", "y", "--arm", "H-Rmatch",
               "--seed", "17", "--epochs", "1", "--out", str(tmp_path / "s.json")])
    assert rc == 3 and not (tmp_path / "s.json").exists()


def _manifest(tmp_path):
    rows = []
    for k in range(12):
        q = [[1, 0, 0], [0, 1, 0], [0.5, 0.5, 0], [0, 0, 1]][k % 4]
        mode = None if k % 4 == 2 else [0, 1, None, 2][k % 4]
        h = -sum(p * math.log(p) for p in q if p > 0) / math.log(3)
        rows.append({"example_id": f"e{k:02d}", "split": "dev" if k < 8 else "test", "vote_probs": q,
                     "unique_mode": mode, "group_id": f"g{k // 2}", "agreement_stratum": "HA",
                     "normalized_entropy": h})
    path = tmp_path / "normlens_examples.jsonl"
    write_once_jsonl(path, rows)
    return path, rows


def _preds(path, rows, shift, seed):
    out = []
    for r in rows:
        base = [math.log(0.1), math.log(0.1), math.log(0.1)]  # native label mass stays <= 1
        if r["unique_mode"] is not None:
            base[r["unique_mode"]] += shift
        out.append({"example_id": r["example_id"], "seed": seed, "condition": "image", "full_logprobs": base})
    write_once_jsonl(path, out)
    return path


def test_calibrate_and_score_end_to_end(tmp_path):
    pytest.importorskip("scipy")
    manifest, rows = _manifest(tmp_path)
    dev = [r for r in rows if r["split"] == "dev"]
    b0 = _preds(tmp_path / "b0_dev.jsonl", dev, 0.2, None)
    b1 = _preds(tmp_path / "b1_dev.jsonl", dev, 1.0, 17)
    assert main(["calibrate-b0", "--manifest", str(manifest), "--predictions", str(b0),
                 "--out", str(tmp_path / "cal.json")]) == 0
    fit = read_json(tmp_path / "cal.json", verify=True)
    assert fit["converged"]
    assert main(["score-normlens", "--manifest", str(manifest), "--split", "dev", "--model", f"B0={b0}",
                 "--model", f"B1={b1}", "--calibration", str(tmp_path / "cal.json"),
                 "--calibration-dev-predictions", str(b0), "--contrast", "B1:B0-cal",
                 "--contrast", "B1:B0", "--out", str(tmp_path / "score.json")]) == 0
    rep = read_json(tmp_path / "score.json", verify=True)
    assert set(rep["models"]) == {"B0", "B1", "B0-cal"}
    assert rep["models"]["B0-cal"]["per_seed"]["None"]["full_nll"] is None
    assert rep["contrasts"]["B1:B0"]["all_examples"]["point"] < 0
    assert rep["contrasts"]["B1:B0"]["b_frozen_comparator"] is True
    b1_other = _preds(tmp_path / "b1_seed29.jsonl", dev, 1.0, 29)
    with pytest.raises(Exception, match="seed IDs do not match"):  # learned-vs-learned needs equal seed IDs
        main(["score-normlens", "--manifest", str(manifest), "--split", "dev", "--model", f"B1={b1}",
              "--model", f"HT={b1_other}", "--contrast", "HT:B1", "--out", str(tmp_path / "s2.json")])
    with pytest.raises(SystemExit):
        main(["score-normlens", "--manifest", str(manifest), "--split", "test", "--model", f"B0={b0}",
              "--out", str(tmp_path / "t.json")])


def _dataset(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import numpy as np

    d = tmp_path / "ds"
    (d / "image").mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        Image.fromarray(rng.integers(0, 255, (40, 48, 3), dtype=np.uint8)).save(d / "image" / name, quality=90)
    write_json_array(d / "high_agreement.jsonl", [rec(0, "a.jpg", "Pet the dog", [1, 1]),
                                                  rec(1, "b.jpg", "Run", [0, 2])])
    write_json_array(d / "mid_agreement.jsonl", [rec(0, "c.jpg", "Sit", [2, 2, 1]), rec(1, "a.jpg", "Bad", [5])])
    return d


def _legacy(tmp_path, d, corrupt=False):
    from grounded_norm_sft.data.images import identify_image

    rows = []
    for name, action, votes in (("a.jpg", "Pet the dog", [1, 1]), ("b.jpg", "Run", [0, 2]), ("c.jpg", "Sit", [2, 2, 1])):
        g = identify_image(d / "image" / name, with_phash=False).rgb_sha256
        if corrupt and name == "c.jpg":
            g = "0" * 64
        counts = [votes.count(c) for c in range(3)]
        top = max(counts)
        mode = counts.index(top) if counts.count(top) == 1 else None
        rows.append({"id": name, "group": g, "action": action, "images": [name], "split": split_for_group(g),
                     "q": [str(Fraction(c, len(votes))) for c in counts], "votes": votes, "mode": mode})
    p = tmp_path / ("legacy_bad.jsonl" if corrupt else "legacy.jsonl")
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_contact_sheets_for_phash_component(tmp_path):
    Image = pytest.importorskip("PIL.Image")
    import numpy as np

    from grounded_norm_sft.data.contact_sheets import write_phash_contact_sheets

    img_dir = tmp_path / "image"
    img_dir.mkdir()
    for name, color in (("a.png", 10), ("a2.png", 11), ("b.png", 200)):
        Image.fromarray(np.full((30, 50, 3), color, dtype=np.uint8)).save(img_dir / name)
    ga, ga2, gb = "a" * 64, "c" * 64, "b" * 64
    examples = [{"rgb_sha256": ga, "group_id": ga, "images": ["a.png"], "votes": [0], "action": "x"},
                {"rgb_sha256": ga2, "group_id": ga, "images": ["a2.png"], "votes": [1], "action": "y"},
                {"rgb_sha256": gb, "group_id": gb, "images": ["b.png"], "votes": [2], "action": "z"}]
    meta = write_phash_contact_sheets(examples, [(ga, ga2, 3)], img_dir, tmp_path / "out", thumb=32)
    assert meta["num_multi_image_groups"] == 1
    (g,) = meta["groups"]
    assert g["group_id"] == ga and [t["rgb_sha256"] for t in g["tiles"]] == [ga, ga2]
    assert g["tiles"][1]["files"] == ["a2.png"] and g["edges"] == [{"a": ga, "b": ga2, "hamming": 3}]
    text = (tmp_path / "out" / "contact_sheets.json").read_text()
    assert "votes" not in text and '"x"' not in text  # no labels/actions in audit metadata
    with Image.open(tmp_path / "out" / g["sheet"]) as im:
        assert im.size == (64, 32)
    with pytest.raises(ValueError):
        write_phash_contact_sheets(examples, [(ga, gb, 2)], img_dir, tmp_path / "out2")


def test_compare_legacy_exact_rgb(tmp_path):
    d = _dataset(tmp_path)
    assert main(["compare-legacy", "--dataset-dir", str(d), "--legacy-manifest", str(_legacy(tmp_path, d)),
                 "--expected-images", "3", "--out", str(tmp_path / "cmp")]) == 0
    rep = read_json(tmp_path / "cmp" / "legacy_comparison.json", verify=True)
    assert rep["rgb"]["status"] == "IDENTICAL" and rep["canonical_summary"]["quarantined"] == 1
    assert main(["compare-legacy", "--dataset-dir", str(d), "--legacy-manifest",
                 str(_legacy(tmp_path, d, corrupt=True)), "--expected-images", "3",
                 "--out", str(tmp_path / "cmp2")]) == 3


def test_prepare_normlens_with_imagehash(tmp_path):
    pytest.importorskip("imagehash")
    d = _dataset(tmp_path)
    out = tmp_path / "prep"
    assert main(["prepare-normlens", "--dataset-dir", str(d), "--out", str(out), "--legacy-manifest",
                 str(_legacy(tmp_path, d)), "--expected-images", "3"]) == 0
    summary = read_json(out / "normlens_summary.json", verify=True)
    assert summary["canonical"]["canonical_inputs"] == 3
    assert summary["status"] == "PROVISIONAL_PRE_SEAL_A_PRE_EGO_OVERLAP"
    assert summary["inventory"]["phash"]["imagehash"]
    assert (out / "contact_sheets" / "contact_sheets.json").exists()
    assert main(["contact-sheets", "--dataset-dir", str(d), "--prepared-dir", str(out),
                 "--out", str(tmp_path / "sheets")]) == 0
    assert read_json(tmp_path / "sheets" / "contact_sheets.json", verify=True)["num_multi_image_groups"] == \
        summary["contact_sheets"]["groups"]
    assert main(["prepare-normlens", "--dataset-dir", str(d), "--out", str(out)]) == 3  # write-once
    corrupt = tmp_path / "prep_bad"
    assert main(["prepare-normlens", "--dataset-dir", str(d), "--out", str(corrupt), "--legacy-manifest",
                 str(_legacy(tmp_path, d, corrupt=True)), "--expected-images", "3"]) == 3
    assert not (corrupt / "normlens_examples.jsonl").exists()
