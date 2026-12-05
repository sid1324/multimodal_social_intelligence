"""Native pinned-source tests. Requires the runtime env (.venv-runtime: exact Transformers commit,
peft, safetensors); skipped elsewhere. Never loads or downloads pretrained weights:

* the full Qwen3.5-9B module tree is built from the pinned config on the META device (no real
  allocation) to check the LoRA target inventory and the exact 18,112,512 arithmetic;
* a REDUCED random-init Qwen3.5 config (4 layers, tiny dims) exercises the multimodal native
  forward, PEFT wrapping, gradients, checkpoint/resume and no-hook checks on CPU. This reduced
  fixture is not verification of the 9B runtime, its CUDA kernels or numerics.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("safetensors")

from grounded_norm_sft.constants import EXPECTED_LORA_PARAMS_TOTAL, LORA_RANK, TOL_FP32_GRAD, TOL_FP32_OUT  # noqa: E402
from grounded_norm_sft.objective import vote_ce  # noqa: E402
from grounded_norm_sft.schedules import build_training_schedule  # noqa: E402
from grounded_norm_sft.runtime import pins as P  # noqa: E402
from grounded_norm_sft.runtime.errors import RuntimeContractError  # noqa: E402
from grounded_norm_sft.runtime.export import assert_native_source  # noqa: E402
from grounded_norm_sft.runtime.lora import apply_lora, enumerate_targets, expected_counts, production_expectation  # noqa: E402
from grounded_norm_sft.runtime.model import (NativeForward, assert_native_model, base_of,  # noqa: E402
                                             frozen_state_sha256, set_train_mode)
from grounded_norm_sft.runtime.train import B1Trainer, TrainingRun  # noqa: E402

PINS = P.load_pins()[0]
IMG, VS, VE = 250, 252, 253
NL_ANS, NB_ANS = [40, 41, 42], [43, 44, 45]
TINY_TEXT = dict(vocab_size=300, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                 num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                 linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
                 layer_types=["linear_attention"] * 3 + ["full_attention"], full_attention_interval=4,
                 attn_output_gate=True, attention_dropout=0.0, rms_norm_eps=1e-6, hidden_act="silu",
                 max_position_embeddings=512, eos_token_id=1, pad_token_id=0, tie_word_embeddings=False,
                 rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                                  "mrope_section": [2, 1, 1], "mrope_interleaved": True})
TINY_VISION = dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64, patch_size=16,
                   spatial_merge_size=2, temporal_patch_size=2, in_channels=3, num_position_embeddings=16,
                   deepstack_visual_indexes=[], hidden_act="gelu_pytorch_tanh")
TINY_LORA_TOTAL = 36_224  # hand-computed: FA 8,192 + 3 x Delta 9,344 at rank 16


def _classes():
    from transformers.models.qwen3_5 import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    return Qwen3_5Config, Qwen3_5ForConditionalGeneration


@pytest.fixture(scope="module", autouse=True)
def pinned_source():
    P.verify_transformers(PINS)  # evidence only counts on the exact pinned source
    P.verify_imported_modeling_module(PINS)


def test_full_9b_tree_on_meta_device():
    cfg_cls, model_cls = _classes()
    cfg = cfg_cls.from_dict(P.receipt_config(PINS))
    with torch.device("meta"):
        model = model_cls._from_config(cfg, attn_implementation="eager", dtype=torch.bfloat16)
    assert all(p.is_meta for p in model.parameters())
    assert assert_native_model(model)["families"] == "DDDF" * 8
    targets = enumerate_targets(model)
    mods = dict(model.named_modules())
    total = sum(LORA_RANK * (mods[t].in_features + mods[t].out_features) for t in targets)
    assert len(targets) == 152 and total == EXPECTED_LORA_PARAMS_TOTAL
    assert production_expectation(P.receipt_config(PINS))["total"] == total
    for p in model.parameters():
        p.requires_grad_(False)
    with pytest.raises(RuntimeContractError, match="meta"):
        frozen_state_sha256(model)  # never fingerprint/clone meta tensors


def tiny_model(seed=0):
    cfg_cls, model_cls = _classes()
    cfg = cfg_cls(text_config=TINY_TEXT, vision_config=TINY_VISION, image_token_id=IMG, video_token_id=251,
                  vision_start_token_id=VS, vision_end_token_id=VE, tie_word_embeddings=False)
    torch.manual_seed(seed)
    m = model_cls._from_config(cfg, attn_implementation="eager", dtype=torch.float32)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.eval()


def image_ser(eid, seed):
    g = torch.Generator().manual_seed(seed)
    ids = [5, 6, 7, VS] + [IMG] * 4 + [VE] + [60 + seed % 50, 9, 10, 11, 12]
    inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
              "pixel_values": torch.randn(16, 3 * 2 * 16 * 16, generator=g), "image_grid_thw": torch.tensor([[1, 4, 4]]),
              "mm_token_type_ids": torch.tensor([[1 if t == IMG else 0 for t in ids]])}
    return SimpleNamespace(example_id=eid, input_ids=ids, final_prompt_row=len(ids) - 1, model_inputs=inputs)


def text_ser(eid, seed):
    ids = [5, 120 + seed % 100, 30, 31, 32]
    inputs = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
              "mm_token_type_ids": torch.zeros(1, len(ids), dtype=torch.long)}
    return SimpleNamespace(example_id=eid, input_ids=ids, final_prompt_row=len(ids) - 1, model_inputs=inputs)


def test_tiny_native_tree_and_counts():
    m = tiny_model()
    assert assert_native_model(m, check_config=False)["families"] == "DDDF"
    targets = enumerate_targets(m, num_layers=4, fa_layers=(3,))
    mods = dict(m.named_modules())
    assert sum(LORA_RANK * (mods[t].in_features + mods[t].out_features) for t in targets) == TINY_LORA_TOTAL
    assert expected_counts(TINY_TEXT)["total"] == TINY_LORA_TOTAL


def test_precomputed_vision_path_equals_direct_and_final_row():
    m = tiny_model()
    ser = image_ser("e", 1)
    with torch.no_grad():
        full = m(**dict(ser.model_inputs), use_cache=False).logits[0]
    native = NativeForward(m, "cpu")(ser, grad=False)
    assert torch.allclose(full[-1], native, **TOL_FP32_OUT)
    other = image_ser("e", 2)
    other.model_inputs["input_ids"], other.input_ids = ser.model_inputs["input_ids"], ser.input_ids
    other.model_inputs["mm_token_type_ids"] = ser.model_inputs["mm_token_type_ids"]
    assert not torch.allclose(NativeForward(m, "cpu")(other, grad=False), native)  # image actually used


def lora_model(seed=0):
    pm, inv = apply_lora(tiny_model(seed), 17, num_layers=4, fa_layers=(3,), expected_total=TINY_LORA_TOTAL)
    return pm, inv


def test_lora_gradients_native_vs_direct_path():
    pm, inv = lora_model()
    assert inv["trainable_params"] == TINY_LORA_TOTAL
    torch.manual_seed(3)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if ".lora_B." in n:
                p.normal_(0, 0.05)
    set_train_mode(pm)
    ser, q = image_ser("e", 4), [0.2, 0.5, 0.3]
    params = [(n, p) for n, p in pm.named_parameters() if p.requires_grad]
    vote_ce(NativeForward(pm, "cpu")(ser, grad=True), NL_ANS, q).backward()
    g_native = {n: p.grad.clone() for n, p in params}
    pm.zero_grad(set_to_none=True)
    base_of(pm).model.rope_deltas = None
    vote_ce(pm(**dict(ser.model_inputs), use_cache=False).logits[0, -1], NL_ANS, q).backward()
    for n, p in params:
        assert torch.allclose(g_native[n], p.grad, **TOL_FP32_GRAD), n
    assert any(float(g.abs().sum()) > 0 for n, g in g_native.items() if ".lora_A." in n)
    assert all(not p.requires_grad for p in base_of(pm).model.visual.parameters())


def tiny_run(run_dir, budget=None):
    pm, inv = lora_model()
    set_train_mode(pm)
    native = NativeForward(pm, "cpu")
    nl = {f"nl-{i:02d}": image_ser(f"nl-{i:02d}", i) for i in range(16)}
    nb = {f"nb-{i:02d}": text_ser(f"nb-{i:02d}", i) for i in range(16)}
    dev = [image_ser(f"dev-{i}", 100 + i) for i in range(2)]
    sers = {**nl, **nb}

    def fwd(task, rec):
        return native(sers[rec["example_id"]], grad=True), (NL_ANS if task == "normlens" else NB_ANS)

    def dev_fn(epoch, ck):
        pm.eval()
        nll = sum(float(vote_ce(native(s, grad=False), NL_ANS, [0.2, 0.5, 0.3])) for s in dev) / len(dev)
        set_train_mode(pm)
        return {"cond_nll": nll}

    schedule = build_training_schedule(sorted(nl), sorted(nb), 17, 2, "B1")
    q = {k: [0.1, 0.6, 0.3] for k in sers}
    tr = B1Trainer([(n, p) for n, p in pm.named_parameters() if p.requires_grad], fwd, schedule,
                   {k: {"example_id": k} for k in nl}, q, {k: {"example_id": k} for k in nb}, q)
    identity = {"arm": "B1", "fixture": "tiny-native", "lora_init_sha256": inv["init_sha256"]}
    return TrainingRun(run_dir, identity, tr, dev_fn, budget=budget), tr, pm


def test_peft_export_two_fresh_reloads(tmp_path):
    """Generated tiny base saved locally; standard PEFT save_pretrained; TWO clean fresh
    from_pretrained + PeftModel.from_pretrained reloads verified by the export contract."""
    import shutil

    from peft import PeftModel
    from safetensors.torch import save_file

    from grounded_norm_sft.runtime.errors import ExportError
    from grounded_norm_sft.runtime.evaluate import prediction_row
    from grounded_norm_sft.runtime.export import assert_adapter_equal, native_repeat_floor, verify_reloads
    from grounded_norm_sft.runtime.lora import adapter_tensors
    from grounded_norm_sft.runtime.runner import _peft_adapter_view
    from grounded_norm_sft.runtime.tensorio import load_tensors

    _, model_cls = _classes()
    base = tiny_model(0)
    base.save_pretrained(str(tmp_path / "base"), safe_serialization=True)  # generated weights only
    pm, _ = apply_lora(base, 17, num_layers=4, fa_layers=(3,), expected_total=TINY_LORA_TOTAL)
    torch.manual_seed(5)
    with torch.no_grad():
        for n, p in pm.named_parameters():
            if ".lora_B." in n:
                p.normal_(0, 0.05)
    pm.eval()
    fixtures = [image_ser(f"fx-{i}", 200 + i) for i in range(4)]
    ids = [s.example_id for s in fixtures]

    def fixture_fn(m):
        nf, out = NativeForward(m, "cpu"), {}
        for s in fixtures:
            r = prediction_row(s.example_id, nf(s, grad=False), NL_ANS, ("A", "B", "C"), seed=17, condition="image",
                               task="normlens", arm="B1")
            out[s.example_id] = {"full_logprobs": r["full_logprobs"], "argmax_token_id": r["argmax_token_id"]}
        return out

    floor, runs = native_repeat_floor(fixture_fn, pm, 3, ids, 3)
    pm.save_pretrained(str(tmp_path / "adapter"), safe_serialization=True)
    saved, _ = load_tensors(tmp_path / "adapter" / "adapter_model.safetensors")
    assert all(t.dtype == torch.float32 for t in saved.values())
    assert_adapter_equal(_peft_adapter_view(saved), _peft_adapter_view(adapter_tensors(pm)))

    def reload_from(adapter_dir, check_saved=True):
        def fn():
            b = model_cls.from_pretrained(str(tmp_path / "base"), local_files_only=True, attn_implementation="eager",
                                          dtype=torch.float32)
            m = PeftModel.from_pretrained(b, str(adapter_dir), is_trainable=False).eval()
            assert_native_source(m)
            if check_saved:
                assert_adapter_equal(_peft_adapter_view(saved),
                                     _peft_adapter_view({n: p for n, p in m.named_parameters() if ".lora_" in n}))
            return fixture_fn(m)
        return fn

    rep = verify_reloads(runs[0], floor, [reload_from(tmp_path / "adapter"), reload_from(tmp_path / "adapter")], ids, 3)
    assert rep["passed"] and len(rep["reloads"]) == 2 and rep["tolerance"] == max(1e-6, 10 * floor)

    altered = tmp_path / "altered"
    shutil.copytree(tmp_path / "adapter", altered)
    bad = dict(saved)
    k = next(k for k in bad if "lora_B" in k)
    bad[k] = bad[k] + 0.5
    (altered / "adapter_model.safetensors").unlink()
    save_file(bad, str(altered / "adapter_model.safetensors"))
    with pytest.raises(ExportError):
        verify_reloads(runs[0], floor, [reload_from(tmp_path / "adapter"), reload_from(altered, check_saved=False)],
                       ids, 3)


class Scripted:
    def __init__(self, answers):
        self.answers = list(answers)

    def allows(self, reserve):
        return self.answers.pop(0) if self.answers else True


def test_tiny_native_training_resume_and_native_checks(tmp_path):
    ref, ref_tr, ref_pm = tiny_run(tmp_path / "ref")
    frozen_before = frozen_state_sha256(ref_pm)
    ref.open(resume=False)
    assert ref.run()["status"] == "complete"
    ref_sel = ref.select()
    assert frozen_state_sha256(ref_pm) == frozen_before
    assert_native_source(ref_pm)  # raises on project hooks/classes or patched forwards

    run, _, _ = tiny_run(tmp_path / "run", budget=Scripted([True, False]))  # stop before epoch-0 dev
    run.open(resume=False)
    assert run.run()["pending_dev_epoch"] == 0
    run2, tr2, _ = tiny_run(tmp_path / "run")
    run2.open(resume=True)
    assert run2.run()["status"] == "complete"
    assert run2.select()["dev_cond_nll"] == ref_sel["dev_cond_nll"]
    for a, b in zip(tr2.params, ref_tr.params):
        assert torch.equal(a, b)
