import pytest
from fake_processor import FakeProcessor

from grounded_norm_sft.prompts import render_ego_sensible, render_normlens_user
from grounded_norm_sft.serializer import (QuarantineError, SerializationError, Serializer, assert_shared_prefix,
                                          serialize_normbank_example, serialize_normlens_example)

IMG = {"grid": (1, 16, 16)}  # 64 merged visual tokens


@pytest.fixture
def ser():
    return Serializer(FakeProcessor())


def test_visual_normlens_boundaries(ser):
    s = ser.normlens("e1", "Pet the dog", IMG, text_only=False)
    assert s.num_visual_tokens == 64 and len(s.image_positions) == 64
    assert s.image_positions == list(range(s.image_positions[0], s.image_positions[0] + 64))
    assert s.decoded_action_span == "Pet the dog"
    assert s.completed_action_row > s.image_positions[-1]
    assert s.suffix_rows[0] == s.completed_action_row and s.suffix_rows[-1] == len(s.input_ids) - 1
    tok = ser.tokenizer
    assert [tok.decode([i]) for i in s.answer_token_ids] == ["A", "B", "C"]
    assert s.rendered.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_action_located_by_offset_even_if_it_repeats_template_text(ser):
    s = ser.normlens("e2", "A", IMG, text_only=False)
    assert s.decoded_action_span == "A" and s.action_token_positions == [s.completed_action_row]
    a = ser.normlens("e3", "Run", IMG, text_only=False)
    b = ser.normlens("e3", "Run", IMG, text_only=False)
    assert assert_shared_prefix(a, b) == a.completed_action_row


def test_condition_must_be_explicit(ser):
    with pytest.raises(SerializationError):
        ser.normlens("e", "Run", None, text_only=False)       # missing image in visual condition
    with pytest.raises(SerializationError):
        ser.normlens("e", "Run", IMG, text_only=True)         # image in text-only condition
    with pytest.raises(TypeError):
        ser.normlens("e", "Run", None)                         # condition is keyword-required
    with pytest.raises(SerializationError):
        ser.normlens("e", "Run", None, text_only=None)
    t = ser.normlens("e", "Run", None, text_only=True)
    assert t.task == "normlens_text_only" and t.image_positions == [] and t.decoded_action_span == "Run"
    with pytest.raises(SerializationError):
        ser.selector_generic("img", None)
    sel = ser.selector_generic("img", IMG)
    assert sel.decoded_action_span == "Describe what is visible in this image."


def test_ego_conditions_and_system_absence(ser):
    opts = ["a", "", "c", "d", "e"]
    with pytest.raises(SerializationError):
        ser.ego("sensible", "x", render_ego_sensible(opts), None, text_only=False, visual_range=(64, 64))
    with pytest.raises(SerializationError):
        ser.ego("sensible_text_only", "x", render_ego_sensible(opts, text_only=True), IMG, text_only=True)
    v = ser.ego("sensible", "x", render_ego_sensible(opts), IMG, text_only=False, visual_range=(64, 64))
    assert v.num_visual_tokens == 64 and "<|im_start|>system" not in v.rendered
    t = ser.ego("sensible_text_only", "x", render_ego_sensible(opts, text_only=True), None, text_only=True)
    assert t.image_positions == []
    with pytest.raises(SerializationError):
        Serializer(FakeProcessor(system_default=True)).ego("sensible_text_only", "x",
                                                           render_ego_sensible(opts, text_only=True), None,
                                                           text_only=True)


def test_manifest_adapters_never_read_labels(ser):
    example = {"example_id": "e9", "action": "Pet the dog", "votes": [0, 0, 1], "vote_probs": [2 / 3, 1 / 3, 0],
               "unique_mode": 0, "source_records": [{"explanations_sha256": "x", "action_raw": "LEAK"}],
               "caption": "LEAK caption", "split": "test"}
    s = serialize_normlens_example(ser, example, IMG, text_only=False)
    assert render_normlens_user("Pet the dog") in s.rendered and "LEAK" not in s.rendered
    nb = serialize_normbank_example(ser, {"example_id": "n1", "setting": "cafe", "behavior": "talk",
                                          "constraints": "[PERSON]'s role is 'barista'", "label_probs": [1, 0, 0],
                                          "label_counts": [9, 0, 0]})
    assert "label" not in nb.rendered and "D = taboo." in nb.rendered
    assert [ser.tokenizer.decode([i]) for i in nb.answer_token_ids] == ["D", "E", "F"]


def test_budget_quarantine():
    s = Serializer(FakeProcessor(), max_tokens=50)
    with pytest.raises(QuarantineError):
        s.normlens("e", "Run", IMG, text_only=False)
    with pytest.raises(QuarantineError):
        Serializer(FakeProcessor()).normlens("e", "Run", {"grid": (1, 8, 8)}, text_only=False)  # 16 < 64
    with pytest.raises(QuarantineError):
        Serializer(FakeProcessor()).normlens("e", "  ", IMG, text_only=False)
