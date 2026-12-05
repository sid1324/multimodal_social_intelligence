"""Ego native paths on CPU: REDUCED random-init Qwen3.5 config (no pretrained weights, no download)
for generate()/cache independence/EOS-cap flags/candidate scoring, and the ACTUAL pinned processor
(/tmp/gn-qwen-processor or GN_PROCESSOR_DIR) for the 1024x512 sheet -> 512 visual tokens boundary.
Not 9B/CUDA verification."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from grounded_norm_sft.runtime import ego as E  # noqa: E402
from grounded_norm_sft.runtime.errors import RuntimeContractError  # noqa: E402
from grounded_norm_sft.runtime.pins import load_pins, verify_imported_modeling_module, verify_transformers  # noqa: E402

PINS = load_pins()[0]
IMG, VS, VE, TERM = 250, 252, 253, 299
TEXT = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
            attn_output_gate=True, attention_dropout=0.0, rms_norm_eps=1e-6, hidden_act="silu",
            max_position_embeddings=512, eos_token_id=1, pad_token_id=0, tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                             "mrope_section": [2, 1, 1], "mrope_interleaved": True})
VISION = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
              spatial_merge_size=2, temporal_patch_size=2, in_channels=3, num_position_embeddings=16,
              deepstack_visual_indexes=[], hidden_act="gelu_pytorch_tanh")


@pytest.fixture(scope="module", autouse=True)
def pinned_source():
    verify_transformers(PINS)
    verify_imported_modeling_module(PINS)


def tiny(eos=1):
    from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    cfg = Qwen3_5Config(text_config=TEXT, vision_config=VISION, image_token_id=IMG, video_token_id=251,
                        vision_start_token_id=VS, vision_end_token_id=VE, tie_word_embeddings=False)
    torch.manual_seed(0)
    m = Qwen3_5ForConditionalGeneration._from_config(cfg, attn_implementation="eager", dtype=torch.float32).eval()
    m.generation_config.eos_token_id = eos  # test fixture's native config (the 9B config is never edited)
    return m


class CharTok:
    """ASCII char-level tokenizer (ids = code points) for the reduced fixture."""

    def __init__(self, merge=False):
        self.merge = merge

    def __call__(self, text, add_special_tokens=False):
        ids = [ord(c) for c in text]
        if self.merge and "\n[" in text:  # deliberately breaks prompt-prefix stability
            k = text.index("\n[")
            ids = ids[:k] + [200] + ids[k + 2:]
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) if i < 128 else f"<{i}>" for i in ids)


def text_ser(text="Pick sensible options:\n"):
    ids = [ord(c) for c in text]
    inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
              "mm_token_type_ids": torch.zeros(1, len(ids), dtype=torch.long)}
    return SimpleNamespace(input_ids=ids, expanded=text, model_inputs=inputs, prompt_sha256="t", num_visual_tokens=0)


def image_ser(seed):
    g = torch.Generator().manual_seed(seed)
    ids = [5, 6, 7, VS] + [IMG] * 4 + [VE] + [60, 61, 62]
    inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
              "pixel_values": torch.randn(16, 1536, generator=g), "image_grid_thw": torch.tensor([[1, 4, 4]]),
              "mm_token_type_ids": torch.tensor([[1 if t == IMG else 0 for t in ids]])}
    return SimpleNamespace(input_ids=ids, expanded=None, model_inputs=inputs, prompt_sha256=f"i{seed}",
                           num_visual_tokens=4)


def greedy_uncached(m, ser, n):
    ids = list(ser.input_ids)
    for _ in range(n):
        inp = dict(ser.model_inputs)
        inp["input_ids"] = torch.tensor([ids])
        inp["attention_mask"] = torch.ones(1, len(ids), dtype=torch.long)
        pad = len(ids) - ser.model_inputs["mm_token_type_ids"].shape[1]
        inp["mm_token_type_ids"] = torch.cat([ser.model_inputs["mm_token_type_ids"],
                                              torch.zeros(1, pad, dtype=torch.long)], 1)
        m.model.rope_deltas = None
        with torch.no_grad():
            ids.append(int(m(**inp, use_cache=False).logits[0, -1].argmax()))
    m.model.rope_deltas = None
    return ids[len(ser.input_ids):]


def test_generation_greedy_cache_independent_and_flags():
    m = tiny(eos=1)
    gen = E.NativeGenerator(m, CharTok(), TERM, "cpu", max_new_tokens=4)
    a1 = gen(image_ser(1))
    gen(text_ser())
    gen(image_ser(2))
    a2 = gen(image_ser(1))
    assert a1["token_ids"] == a2["token_ids"]  # no state carried between independent calls
    if not a1["eos"]:
        assert a1["token_ids"] == greedy_uncached(m, image_ser(1), 4) and a1["cap_hit"] and a1["gen_len"] == 4
    first = a1["token_ids"][0]
    m2 = tiny(eos=first)
    r = E.NativeGenerator(m2, CharTok(), TERM, "cpu", max_new_tokens=4)(image_ser(1))
    assert r["eos"] and r["gen_len"] == 1 and not r["cap_hit"] and r["native_eos_ids"] == [first]


def test_generator_refuses_missing_native_eos_and_train_mode():
    m = tiny(eos=None)
    with pytest.raises(RuntimeContractError, match="eos"):
        E.NativeGenerator(m, CharTok(), TERM, "cpu")
    m = tiny()
    gen = E.NativeGenerator(m, CharTok(), TERM, "cpu", max_new_tokens=2)
    m.train()
    with pytest.raises(RuntimeContractError, match="eval"):
        gen(text_ser())


def test_candidate_scores_match_teacher_forcing_and_prefix_checks():
    from grounded_norm_sft.ego.rotations import candidate_text

    m = tiny()
    ser = text_ser()
    res = E.candidate_scores(m, CharTok(), ser, TERM, "cpu")
    assert len(res["logprobs"]) == 32 and res["mass"] <= 1 + 1e-6
    for mask in (0, 5, 31):
        seq = [ord(c) for c in candidate_text(mask)] + [TERM]
        ids = ser.input_ids + seq
        with torch.no_grad():
            lp = torch.log_softmax(m(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float(), -1)
        manual = sum(float(lp[len(ser.input_ids) - 1 + k, t]) for k, t in enumerate(seq))
        assert res["logprobs"][mask] == pytest.approx(manual, abs=1e-4)
        assert res["token_lengths"][mask] == len(seq)  # summed, never length-normalized
    with pytest.raises(RuntimeContractError, match="prefix"):
        E.candidate_scores(m, CharTok(merge=True), text_ser("Pick:\n"), TERM, "cpu")


PROC = Path(os.environ.get("GN_PROCESSOR_DIR", "/tmp/gn-qwen-processor"))


@pytest.mark.skipif(not PROC.is_dir(), reason="pinned processor assets not staged locally")
def test_actual_processor_ego_sheet_boundary():
    Image = pytest.importorskip("PIL.Image")
    from grounded_norm_sft.prompts import render_ego_best, render_ego_sensible
    from grounded_norm_sft.runtime.model import load_processor
    from grounded_norm_sft.serializer import Serializer, SerializationError

    processor, rep = load_processor(str(PROC), PINS, require_pin=False)
    budget = E.configure_ego_processor(processor)
    assert budget["after"]["longest_edge"] == 524288
    ser = Serializer(processor, max_tokens=8192)
    beh = ["wave", "leave", "take a photo", "help", ""]
    sheet = Image.new("RGB", (1024, 512), (10, 20, 30))
    s = ser.ego("ego_best", "x", render_ego_best(beh), sheet, text_only=False, visual_range=E.EGO_VISUAL_RANGE)
    assert s.num_visual_tokens == 512
    t = ser.ego("ego_sensible_text_only", "x", render_ego_sensible(beh, text_only=True), None, text_only=True)
    assert t.num_visual_tokens == 0 and not t.image_positions
    with pytest.raises(SerializationError):
        ser.ego("ego_best", "x", render_ego_best(beh), None, text_only=False)  # media required, no fallback
    term = rep["tokens"]["assistant_turn_terminator"]["id"]
    assert term == 248046 != rep["tokens"]["config_text_eos"]["id"]
    sens = ser.ego("ego_sensible", "x", render_ego_sensible(beh), sheet, text_only=False,
                   visual_range=E.EGO_VISUAL_RANGE)
    seqs = E.candidate_sequences(processor.tokenizer, sens, term)  # actual tokenizer prefix/prefix-free checks
    assert len(seqs) == 32 and all(s[-1] == term for s in seqs)
    print({"ego_best_prompt_tokens": len(s.input_ids), "text_only_tokens": len(t.input_ids)})
