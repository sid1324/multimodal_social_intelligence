"""LoRA scope/count logic on an explicitly scaled synthetic module tree. The production count is
asserted separately from the pinned config (and on the native meta-device tree in
test_runtime_native.py); nothing here weakens the 18,112,512 expectation."""

import re

import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from grounded_norm_sft.constants import EXPECTED_LORA_PARAMS_TOTAL, LORA_RANK  # noqa: E402
from grounded_norm_sft.runtime import lora as L  # noqa: E402
from grounded_norm_sft.runtime.errors import InventoryError  # noqa: E402
from grounded_norm_sft.runtime.pins import load_pins, receipt_config  # noqa: E402

TINY_TEXT = {"hidden_size": 8, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
             "attn_output_gate": True, "linear_num_key_heads": 2, "linear_key_head_dim": 4,
             "linear_num_value_heads": 4, "linear_value_head_dim": 4,
             "layer_types": ["linear_attention"] * 3 + ["full_attention"]}
TINY_TOTAL = 6400  # hand-computed: FA 1024 x 1 + Delta 1792 x 3 at rank 16


def tiny_tree(fa_extra=None, fused=False):
    root = nn.Module()
    root.model = nn.Module()
    root.model.language_model = nn.Module()
    layers = nn.ModuleList()
    for i in range(4):
        layer = nn.Module()
        if i == 3:
            a = nn.Module()
            a.q_proj, a.k_proj = nn.Linear(8, 16, bias=False), nn.Linear(8, 4, bias=False)
            a.v_proj, a.o_proj = nn.Linear(8, 4, bias=False), nn.Linear(8, 8, bias=False)
            layer.self_attn = a
        else:
            d = nn.Module()
            d.in_proj_qkv, d.in_proj_z = nn.Linear(8, 32, bias=False), nn.Linear(8, 16, bias=False)
            d.in_proj_a, d.in_proj_b = nn.Linear(8, 4, bias=False), nn.Linear(8, 4, bias=False)
            d.out_proj = nn.Linear(16, 8, bias=False)
            if fused and i == 0:
                d.in_proj_qkvz = nn.Linear(8, 48, bias=False)
            layer.linear_attn = d
        layer.mlp = nn.Linear(8, 8)
        layers.append(layer)
    if fa_extra:
        fa_extra(layers)
    root.model.language_model.layers = layers
    vis = nn.Module()
    blk = nn.Module()
    blk.qkv, blk.proj, blk.out_proj = nn.Linear(8, 24), nn.Linear(8, 8), nn.Linear(8, 8)  # decoy names
    vis.blocks = nn.ModuleList([blk])
    root.model.visual = vis
    return root


def enumerate_tiny(root):
    return L.enumerate_targets(root, num_layers=4, fa_layers=(3,))


def test_production_expectation_from_pinned_config():
    counts = L.production_expectation(receipt_config(load_pins()[0]))
    assert counts["total"] == EXPECTED_LORA_PARAMS_TOTAL == 18_112_512
    assert (counts["fa_layers"], counts["delta_layers"]) == (8, 24)
    names = L.expected_target_names()
    assert len(names) == 152 == len(set(names))


def test_regex_scope():
    rx = re.compile(L.target_regex())
    for n in L.expected_target_names():
        assert rx.fullmatch(n)
    for n in ("model.visual.blocks.0.attn.proj", "model.language_model.layers.0.mlp.down_proj",
              "model.language_model.layers.3.self_attn.q_norm", "lm_head",
              "model.language_model.layers.0.linear_attn.in_proj_qkvz"):
        assert not rx.fullmatch(n)


def test_scaled_count_matches_actual_modules():
    root = tiny_tree()
    targets = enumerate_tiny(root)
    mods = dict(root.named_modules())
    actual = sum(LORA_RANK * (mods[t].in_features + mods[t].out_features) for t in targets)
    assert len(targets) == 19 and all(not t.startswith("model.visual") for t in targets)
    assert actual == L.expected_counts({**TINY_TEXT})["total"] == TINY_TOTAL


def test_fused_and_wrong_family_and_nonlinear_stop():
    with pytest.raises(InventoryError, match="fused"):
        enumerate_tiny(tiny_tree(fused=True))

    def add_delta_to_fa(layers):
        layers[3].linear_attn = nn.Module()
    with pytest.raises(InventoryError):
        enumerate_tiny(tiny_tree(fa_extra=add_delta_to_fa))

    def conv_target(layers):
        layers[0].linear_attn.in_proj_z = nn.Conv1d(8, 16, 1)
    with pytest.raises(InventoryError, match="nn.Linear"):
        enumerate_tiny(tiny_tree(fa_extra=conv_target))


def attach_fake_lora(root, targets, dtype=torch.float32):
    mods = dict(root.named_modules())
    for p in root.parameters():
        p.requires_grad_(False)
    for t in targets:
        m = mods[t]
        m.lora_A = nn.ModuleDict({"default": nn.Linear(m.in_features, LORA_RANK, bias=False).to(dtype)})
        m.lora_B = nn.ModuleDict({"default": nn.Linear(LORA_RANK, m.out_features, bias=False).to(dtype)})
    return root


def test_inventory_accepts_exact_scope():
    root = tiny_tree()
    targets = enumerate_tiny(root)
    inv = L.lora_inventory(attach_fake_lora(root, targets), targets, TINY_TOTAL)
    assert inv["trainable_params"] == TINY_TOTAL and inv["target_modules"] == 19


def test_inventory_rejects_violations():
    root = tiny_tree()
    targets = enumerate_tiny(root)
    with pytest.raises(InventoryError, match="FP32"):
        L.lora_inventory(attach_fake_lora(tiny_tree(), targets, torch.bfloat16), targets, TINY_TOTAL)
    r = attach_fake_lora(tiny_tree(), targets)
    r.model.language_model.layers[0].mlp.weight.requires_grad_(True)
    with pytest.raises(InventoryError, match="outside"):
        L.lora_inventory(r, targets, TINY_TOTAL)
    r = attach_fake_lora(tiny_tree(), targets)
    with pytest.raises(InventoryError, match="expected"):
        L.lora_inventory(r, targets, TINY_TOTAL + 1)
    r = attach_fake_lora(tiny_tree(), targets)
    del dict(r.named_modules())[targets[0]].lora_B
    with pytest.raises(InventoryError):
        L.lora_inventory(r, targets, TINY_TOTAL)


def test_adapter_hash_and_load():
    root = attach_fake_lora(tiny_tree(), enumerate_tiny(tiny_tree()))
    t1 = L.adapter_tensors(root)
    h = L.adapter_sha256(t1)
    assert h == L.adapter_sha256(L.adapter_tensors(root))
    t2 = {k: v.clone() for k, v in t1.items()}
    k0 = sorted(t2)[0]
    t2[k0].view(-1)[0] += 1
    assert L.adapter_sha256(t2) != h
    L.load_adapter_tensors(root, t2)
    assert torch.equal(dict(root.named_parameters())[k0], t2[k0])
    with pytest.raises(InventoryError):
        L.load_adapter_tensors(root, {k: v.double() for k, v in t2.items()})


def test_peft_wrapping_on_scaled_tree():
    pytest.importorskip("peft")
    root = tiny_tree().to(torch.bfloat16)
    m1, inv1 = L.apply_lora(root, 17, num_layers=4, fa_layers=(3,), expected_total=TINY_TOTAL)
    assert inv1["trainable_params"] == TINY_TOTAL
    assert all(p.dtype == torch.float32 for n, p in m1.named_parameters() if p.requires_grad)
    assert set(inv1["frozen_dtype_tensor_counts"]) == {"torch.bfloat16"}
    _, inv2 = L.apply_lora(tiny_tree().to(torch.bfloat16), 17, num_layers=4, fa_layers=(3,), expected_total=TINY_TOTAL)
    _, inv3 = L.apply_lora(tiny_tree().to(torch.bfloat16), 29, num_layers=4, fa_layers=(3,), expected_total=TINY_TOTAL)
    assert inv1["init_sha256"] == inv2["init_sha256"] != inv3["init_sha256"]
