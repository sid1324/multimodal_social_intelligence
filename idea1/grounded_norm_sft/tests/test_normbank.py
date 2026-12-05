import pytest
from conftest import real_path

from grounded_norm_sft.data import normbank

HEADER = ["setting", "behavior", "setting-behavior", "constraints", "constraints_given", "constraint_predict",
          "norm", "label", "split"]


def row(setting, behavior, constraints, norm, split, label=None):
    lab = {"taboo": "0", "normal": "1", "expected": "2"}[norm] if label is None else label
    return {"setting": setting, "behavior": behavior, "setting-behavior": f"{setting} [BEHAVIOR] {behavior}",
            "constraints": constraints, "constraints_given": "", "constraint_predict": "", "norm": norm,
            "label": lab, "split": split}


C = "[PERSON]'s role is 'barista'"


def test_dedupe_aggregate_and_split_priority():
    rows = [row("cafe", "talk", C, "taboo", "train"),
            row("cafe", "talk", C, "taboo", "train"),        # exact duplicate row -> once
            row("cafe", "talk", C, "normal", "train"),       # distinct row, same input -> distribution
            row("cafe ", "talk", C, "expected", "test"),     # NFC/trim-equal input in test -> test wins
            row("park", "run", C, "normal", "val"),          # val alias -> dev
            row("park", "run", C, "expected", "train")]      # lower priority copy quarantined
    res = normbank.canonicalize(rows, HEADER, normbank.NormBankFieldMap())
    by = {(e["setting"], e["behavior"]): e for e in res["examples"]}
    assert res["summary"]["raw_rows"] == 6 and res["summary"]["exact_duplicate_rows"] == 1
    cafe = by[("cafe", "talk")]
    assert cafe["split"] == "test" and cafe["label_probs"] == [0.0, 0.0, 1.0]
    park = by[("park", "run")]
    assert park["split"] == "dev" and park["label_counts"] == [0, 1, 0]
    assert res["summary"]["cross_split_quarantined_copies"] == 3
    assert res["summary"]["setting_behavior_split_violations"] == 0
    assert cafe["constraints"] == C and cafe["constraints_structured_json"] is False


def test_conflicting_train_labels_form_distribution():
    rows = [row("cafe", "talk", C, "taboo", "train"), row("cafe", "talk", C, "normal", "train"),
            row("cafe", "talk", C, "normal", "train", label="1 ")]
    res = normbank.canonicalize(rows, HEADER, normbank.NormBankFieldMap())
    (e,) = res["examples"]
    assert e["label_counts"] == [1, 2, 0] and e["conflicting_labels"] is True


def test_label_and_split_validation():
    with pytest.raises(normbank.NormBankSchemaError):
        normbank.canonicalize([row("a", "b", C, "taboo", "train", label="2")], HEADER, normbank.NormBankFieldMap())
    with pytest.raises(normbank.NormBankSchemaError):
        normbank.canonicalize([row("a", "b", C, "taboo", "holdout")], HEADER, normbank.NormBankFieldMap())
    with pytest.raises(normbank.NormBankSchemaError):
        normbank.canonicalize([], ["setting"], normbank.NormBankFieldMap())


def test_constraints_never_evaluated():
    assert normbank.constraints_text("['a', 'b']") == ("['a', 'b']", False)  # python repr, not JSON
    assert normbank.constraints_text('["b", "a"]') == ('["b", "a"]', True)
    assert normbank.constraints_text("__import__('os')") == ("__import__('os')", False)


def test_retention_subset_order_and_cap():
    exs = [{"example_id": f"{i:04d}", "split": "test" if i % 2 else "train"} for i in range(50)]
    sub = normbank.retention_subset(exs)
    assert len(sub) == 25 and len(set(sub)) == 25 and all(int(i) % 2 for i in sub)


def test_real_normbank_schema_read_only():
    rows, header, _ = normbank.load_rows(real_path("GNSFT_NORMBANK_CSV"))
    assert header == HEADER and len(rows) == 155423
    res = normbank.canonicalize(rows, header, normbank.NormBankFieldMap())
    assert res["summary"]["raw_rows"] == 155423 and res["summary"]["canonical_inputs"] > 0
