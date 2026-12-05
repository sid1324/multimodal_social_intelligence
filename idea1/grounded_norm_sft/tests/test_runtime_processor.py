"""Processor-only verification. The regression fixture runs the ACTUAL pinned processor at
/tmp/gn-qwen-processor (override with GN_PROCESSOR_DIR) on a synthetic 512x512 image; no model
weights. Expected IDs are the values observed in the root's processor-only smoke on 2026-10-22
(A/B/C 32,33,34; D/E/F 35,36,37; 256 visual tokens; <|im_end|> 248046 distinct from config eos
248044) — a regression lock, not a model result."""

import os
from pathlib import Path

import pytest

from grounded_norm_sft.runtime.errors import MissingImageError
from grounded_norm_sft.runtime.pins import load_pins
from grounded_norm_sft.runtime.processor_check import verify_processor

PROC = Path(os.environ.get("GN_PROCESSOR_DIR", "/tmp/gn-qwen-processor"))


def test_missing_image_fails_before_processor_load(tmp_path):
    with pytest.raises(MissingImageError):
        verify_processor(str(tmp_path / "no-processor"), str(tmp_path / "absent.jpg"), "Wave.", "x", load_pins()[0])


@pytest.mark.skipif(not PROC.is_dir(), reason="pinned processor assets not staged locally")
def test_actual_processor_regression(tmp_path):
    pytest.importorskip("transformers")
    Image = pytest.importorskip("PIL.Image")
    img = tmp_path / "synthetic.png"
    Image.new("RGB", (512, 512), (90, 140, 200)).save(img)
    rep = verify_processor(str(PROC), str(img), "Wave hello to the person nearby.", "cpu-regression", load_pins()[0])
    assert rep["passed"] and rep["pinned_transformers"]
    nl, txt, nb = rep["normlens_image"], rep["normlens_text_only"], rep["normbank_synthetic"]
    assert nl["answer_token_ids"] == txt["answer_token_ids"] == [32, 33, 34]
    assert nb["answer_token_ids"] == [35, 36, 37]
    assert nl["num_visual_tokens"] == 256 and nl["num_tokens"] <= 1024
    assert nl["image_last"] < nl["completed_action_row"] < nl["final_prompt_row"] == nl["num_tokens"] - 1
    toks = rep["processor"]["tokens"]
    assert toks["assistant_turn_terminator"]["id"] == 248046
    assert toks["config_text_eos"]["id"] == 248044 != toks["assistant_turn_terminator"]["id"]
    assert toks["tokenizer_eos"]["token"] == "<|im_end|>"
    assert rep["processor"]["image_budget"]["after"] == {"shortest_edge": 65536, "longest_edge": 262144}
    assert all(p["ok"] and 64 <= p["visual_tokens"] <= 256 for p in rep["budget_probes"].values())
    assert rep["budget_probes"]["square_512x512"]["visual_tokens"] == 256
