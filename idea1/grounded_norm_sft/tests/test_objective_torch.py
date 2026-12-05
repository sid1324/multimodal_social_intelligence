"""CPU tiny-tensor checks of the one-token objective, B1 = eta-0 equivalence and resume.
These use a toy model, NOT Qwen3.5; they do not verify the real trainer (next slice)."""

import io
import math

import pytest

torch = pytest.importorskip("torch")

from grounded_norm_sft.lr_schedule import lr_factor  # noqa: E402
from grounded_norm_sft.objective import (ObjectiveError, answer_logprobs, conditional_from_full,  # noqa: E402
                                         final_row_logits, last_nonpad_index, logits_to_keep_parity, vote_ce)

V, H = 50, 8
IDS = [7, 11, 13]


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = torch.nn.Embedding(V, H)
        self.proj = torch.nn.Linear(H, V)

    def forward(self, ids):
        return self.proj(torch.tanh(self.emb(ids).cumsum(1)))  # [B,T,V]


def test_last_position_full_vocab_ce():
    torch.manual_seed(0)
    logits = torch.randn(1, 6, V)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])
    last = int(last_nonpad_index(mask)[0])
    assert last == 3
    q = [0.25, 0.5, 0.25]
    ce = vote_ce(logits[0, last], IDS, q)
    ref = -sum(qc * torch.log_softmax(logits[0, 3].double(), -1)[i] for qc, i in zip(q, IDS))
    assert float(ce) == pytest.approx(float(ref), abs=1e-5)
    # full-vocabulary normalization: not a 3-way softmax
    three = -sum(qc * torch.log_softmax(logits[0, 3, IDS], -1)[k] for k, qc in enumerate(q))
    assert float(ce) > float(three)
    with pytest.raises(ValueError):
        vote_ce(logits[0, last], IDS, [0.5, 0.6, 0.0])


def test_objective_rejects_corrupt_inputs():
    row = torch.randn(V)
    for bad_q in ([float("nan"), 0.5, 0.5], [-0.1, 0.6, 0.5], [0.5, 0.5], [0.25, 0.25, 0.25, 0.25],
                  [float("inf"), 0.0, 0.0]):
        with pytest.raises(ObjectiveError):
            vote_ce(row, IDS, bad_q)
    for bad_ids in ([7, 7, 13], [7, 11, V], [-1, 11, 13], []):
        with pytest.raises(ObjectiveError):
            vote_ce(row, bad_ids, [1 / 3] * 3 if len(bad_ids) == 3 else [])
    bad = row.clone()
    bad[0] = float("nan")
    with pytest.raises(ObjectiveError):
        vote_ce(bad, IDS, [1.0, 0.0, 0.0])
    with pytest.raises(ObjectiveError):
        vote_ce(torch.randn(2, V), IDS, [1.0, 0.0, 0.0])
    with pytest.raises(ObjectiveError):
        last_nonpad_index(torch.tensor([[1, 1, 0], [0, 0, 0]]))
    assert last_nonpad_index(torch.tensor([[1, 1, 0], [1, 0, 0]])).tolist() == [1, 0]


class _Out:
    def __init__(self, logits):
        self.logits = logits


class ToyLM(Toy):
    """HF-style: logits_to_keep=k computes the vocabulary projection for the last k positions only."""

    def forward(self, input_ids, use_cache=False, logits_to_keep=0):
        h = torch.tanh(self.emb(input_ids).cumsum(1))
        if logits_to_keep:
            h = h[:, -logits_to_keep:]
        return _Out(self.proj(h))


def test_logits_to_keep_parity_and_guard():
    torch.manual_seed(3)
    model = ToyLM()
    inputs = {"input_ids": torch.randint(0, V, (1, 9))}
    assert logits_to_keep_parity(model, inputs) <= 1e-6
    full = final_row_logits(model, inputs, 8)
    kept = final_row_logits(model, inputs, 8, logits_to_keep=True)
    assert kept.shape == (V,)
    torch.testing.assert_close(full, kept, atol=1e-6, rtol=0)
    with pytest.raises(ObjectiveError):
        final_row_logits(model, inputs, 7, logits_to_keep=True)  # final row must be the last position


def test_conditional_identity():
    lp = answer_logprobs(torch.randn(V), IDS).double()
    cond, log_mass = conditional_from_full(lp)
    q = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
    full_nll, cond_nll = -(q * lp).sum(), -(q * cond).sum()
    assert float(full_nll) == pytest.approx(float(cond_nll - log_mass), abs=1e-12)


def _grads(model):
    return [p.grad.detach().clone() for p in model.parameters()]


def test_half_clean_pair_equals_b1_and_sequential_equals_summed():
    torch.manual_seed(1)
    model = Toy()
    ids = torch.randint(0, V, (1, 5))
    q = [0.1, 0.6, 0.3]

    def ce():
        return vote_ce(model(ids)[0, -1], IDS, q)

    model.zero_grad()
    ce().backward()
    g_b1 = _grads(model)
    model.zero_grad()
    (0.5 * ce()).backward()
    (0.5 * ce()).backward()  # eta=0 "perturbed" branch == clean branch with dropout 0
    g_pair = _grads(model)
    for a, b in zip(g_b1, g_pair):
        torch.testing.assert_close(a, b, atol=5e-5, rtol=5e-4)
    model.zero_grad()
    (0.5 * ce() + 0.5 * ce() + 0.25 * ce()).backward()
    g_sum = _grads(model)
    model.zero_grad()
    for w in (0.5, 0.5, 0.25):
        (w * ce()).backward()
    for a, b in zip(g_sum, _grads(model)):
        torch.testing.assert_close(a, b, atol=5e-5, rtol=5e-4)


def _make(total):
    torch.manual_seed(5)
    model = Toy()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: lr_factor(min(u, total - 1), total))
    return model, opt, sched


def _step(model, opt, sched, step):
    g = torch.Generator().manual_seed(1000 + step)
    ids = torch.randint(0, V, (1, 4), generator=g)
    opt.zero_grad()
    vote_ce(model(ids)[0, -1], IDS, [0.2, 0.3, 0.5]).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    sched.step()


def test_optimizer_scheduler_resume_equivalence():
    total = 8
    m1, o1, s1 = _make(total)
    for u in range(total):
        _step(m1, o1, s1, u)
    m2, o2, s2 = _make(total)
    for u in range(4):
        _step(m2, o2, s2, u)
    buf = io.BytesIO()
    torch.save({"model": m2.state_dict(), "opt": o2.state_dict(), "sched": s2.state_dict(),
                "rng": torch.get_rng_state(), "cursor": 4}, buf)
    buf.seek(0)
    state = torch.load(buf)
    m3, o3, s3 = _make(total)
    m3.load_state_dict(state["model"])
    o3.load_state_dict(state["opt"])
    s3.load_state_dict(state["sched"])
    torch.set_rng_state(state["rng"])
    for u in range(state["cursor"], total):
        _step(m3, o3, s3, u)
    for a, b in zip(m1.parameters(), m3.parameters()):
        assert torch.equal(a, b)
    assert math.isclose(o1.param_groups[0]["lr"], o3.param_groups[0]["lr"])
