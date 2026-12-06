"""
Step 20: where is the signal for choosing a modality, if not in the question?

Runs on the development clips only (gate_results_v2/dev_clips.txt), so the final test stays
untouched. Three checks:

  1. Clip. Does the winning modality cluster by clip? If audio beats video on one question
     about a clip, does it tend to beat video on the other questions about that clip too?
     Measured with a permutation test, plus a realistic "clip gate": for each question, pick
     the condition that did best on the OTHER questions about the same clip.
  2. Confidence. Can Qwen's own confidence under each condition pick the winner? A simple rule
     (trust the most confident condition) and a small learned gate on confidence features,
     with the same grouped cross-validation as the trained gates.
  3. LLM prior (if llm_gate_scores.jsonl from 19_llm_gate.py is present). The zero-shot LLM
     gate as is, a version with its weights recalibrated by cross-validation, and whether its
     audio-vs-video lean predicts where audio actually beats video.

Usage (Mac, same folder as the results):
    python 20_diagnostics.py qwen_siq2_scores_all.jsonl [llm_gate_scores.jsonl]
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

GATE = ["video", "audio", "both"]
N_OPT = 4
EPS = 1e-6
iV, iA, iB = 0, 1, 2


def load(path, dev_clips):
    by, meta = defaultdict(dict), {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status", "ok") != "ok":
            continue
        by[r["qid"]][r["condition"]] = r
        meta[r["qid"]] = r
    qids = sorted(q for q, c in by.items() if all(k in c for k in GATE)
                  and (dev_clips is None or meta[q]["vid"] in dev_clips))
    P = np.array([[[by[q][c][f"p_{k}"] for k in range(1, N_OPT + 1)] for c in GATE] for q in qids],
                 dtype=np.float32)
    P = P / np.clip(P.sum(-1, keepdims=True), EPS, None)
    y = np.array([meta[q]["correct"] - 1 for q in qids])
    corr = (P.argmax(2) == y[:, None]).astype(np.float32)
    return {"qids": qids, "P": P, "y": y, "corr": corr,
            "informative": (corr.sum(1) > 0) & (corr.sum(1) < 3),
            "vid": np.array([meta[q]["vid"] for q in qids])}


def boot_diff(a, b, vid, n=2000, seed=0):
    clips, inv = np.unique(vid, return_inverse=True)
    sd = np.bincount(inv, weights=a - b, minlength=len(clips))
    cnt = np.bincount(inv, minlength=len(clips))
    idx = np.random.default_rng(seed).integers(0, len(clips), size=(n, len(clips)))
    diffs = sd[idx].sum(1) / cnt[idx].sum(1)
    return (a - b).mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def line(name, hard, d, extra=""):
    both = d["corr"][:, iB]
    inf = d["informative"]
    m, lo, hi = boot_diff(hard, both, d["vid"])
    print(f"  {name:<34} {hard.mean():>6.1%} {hard[inf].mean():>9.1%}   "
          f"{m:+.1%} [{lo:+.1%}, {hi:+.1%}]  {extra}")


def header():
    print(f"  {'gate':<34} {'hard':>6} {'hard-inf':>9}   vs both [95% CI]")


# ---------------------------------------------------------------- 1. clip

def clip_check(d, n_perm=2000):
    corr, vid, inf = d["corr"], d["vid"], d["informative"]
    adv = corr[:, iA] - corr[:, iV]          # +1 audio right & video wrong, -1 the reverse
    clips, inv = np.unique(vid, return_inverse=True)

    def loo_corr(labels_inv):
        s = np.bincount(labels_inv, weights=adv, minlength=len(clips))
        c = np.bincount(labels_inv, minlength=len(clips))
        ok = c[labels_inv] > 1
        loo = (s[labels_inv] - adv) / np.maximum(c[labels_inv] - 1, 1)
        return np.corrcoef(adv[ok], loo[ok])[0, 1]

    obs = loo_corr(inv)
    rng = np.random.default_rng(0)
    null = np.array([loo_corr(rng.permutation(inv)) for _ in range(n_perm)])
    p = (np.sum(null >= obs) + 1) / (n_perm + 1)
    print("\n== 1. Does the winner cluster by clip?")
    print(f"  audio-vs-video advantage: correlation with the same clip's other questions "
          f"r = {obs:+.3f} (shuffled clips: {null.mean():+.3f} +/- {null.std():.3f}), p = {p:.4f}")

    # clip gate: choose the condition with the best accuracy on the other questions of this clip
    s = np.stack([np.bincount(inv, weights=corr[:, k], minlength=len(clips)) for k in range(3)], 1)
    c = np.bincount(inv, minlength=len(clips))
    loo_acc = (s[inv] - corr) / np.maximum(c[inv] - 1, 1)[:, None]
    loo_acc[:, iB] += 1e-3                    # ties go to "both"
    choice = loo_acc.argmax(1)
    hard = corr[np.arange(len(choice)), choice]
    header()
    line("clip gate (best on same-clip others)", hard, d,
         "picks " + "/".join(f"{x:.0%}" for x in np.bincount(choice, minlength=3) / len(choice)))
    print("  (the clip gate peeks at other questions' answers about the clip, so it's an upper")
    print("   reference for what clip-level features could give, not a deployable gate)")


# ---------------------------------------------------------------- small trained gates

class Lin(nn.Module):
    def __init__(self, d, hidden=16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 3))

    def forward(self, X):
        return self.net(X)


def pick_loss(logits, corr, inf):
    w = torch.softmax(logits, -1)
    return -torch.log((w[inf] * corr[inf]).sum(1).clamp_min(EPS)).mean()


def cv_gate(F, d, folds=5, seeds=3):
    """Grouped-by-clip CV for a small gate on features F (n x k). Returns weights (n x 3)."""
    vid = d["vid"]
    F = (F - F.mean(0)) / (F.std(0) + 1e-6)
    Ft = torch.tensor(F, dtype=torch.float32)
    C = torch.tensor(d["corr"])
    I = torch.tensor(d["informative"])
    rng = np.random.default_rng(0)
    clips = np.unique(vid)
    rng.shuffle(clips)
    fold_of = {c: i % folds for i, c in enumerate(clips)}
    fold = np.array([fold_of[v] for v in vid])
    W = np.zeros((len(vid), 3), dtype=np.float32)
    for k in range(folds):
        te, trall = np.where(fold == k)[0], np.where(fold != k)[0]
        inner = set(np.unique(vid[trall])[::7])
        va = np.array([i for i in trall if vid[i] in inner])
        tr = np.array([i for i in trall if vid[i] not in inner])
        for s in range(seeds):
            torch.manual_seed(s)
            m = Lin(F.shape[1])
            opt = torch.optim.Adam(m.parameters(), lr=1e-2, weight_decay=1e-3)
            best, state, bad = 1e9, None, 0
            for _ in range(500):
                opt.zero_grad()
                pick_loss(m(Ft[tr]), C[tr], I[tr]).backward()
                opt.step()
                with torch.no_grad():
                    v = pick_loss(m(Ft[va]), C[va], I[va]).item()
                if v < best - 1e-5:
                    best, bad, state = v, 0, {a: b.clone() for a, b in m.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 50:
                        break
            m.load_state_dict(state)
            with torch.no_grad():
                W[te] += torch.softmax(m(Ft[te]), -1).numpy() / seeds
    return W


def hard_of(W, d):
    return d["corr"][np.arange(len(W)), W.argmax(1)]


def picks(W):
    return "picks " + "/".join(f"{x:.0%}" for x in np.bincount(W.argmax(1), minlength=3) / len(W))


# ---------------------------------------------------------------- 2. confidence

def confidence_check(d):
    P = d["P"]
    maxp = P.max(2)                                           # n x 3
    ent = -(P * np.log(P + EPS)).sum(2)
    preds = P.argmax(2)
    agree = np.stack([(preds[:, 0] == preds[:, 1]), (preds[:, 0] == preds[:, 2]),
                      (preds[:, 1] == preds[:, 2])], 1).astype(np.float32)
    print("\n== 2. Can Qwen's own confidence pick the winner?")
    header()
    rule = maxp.copy()
    rule[:, iB] += 1e-6
    line("rule: trust the most confident", hard_of(rule, d), d, picks(rule))
    F = np.concatenate([maxp, ent, agree], 1)
    W = cv_gate(F, d)
    line("learned gate on confidence (CV)", hard_of(W, d), d, picks(W))


# ---------------------------------------------------------------- 3. LLM prior

def llm_check(d, llm_path):
    rows = {json.loads(l)["qid"]: json.loads(l) for l in open(llm_path)}
    keep = np.array([q in rows for q in d["qids"]])
    if keep.sum() == 0:
        print("\n== 3. LLM prior: no matching questions in", llm_path)
        return
    if not keep.all():
        print(f"\n(LLM scores cover {keep.sum()} of {len(keep)} dev questions; using those)")
    sub = {k: (v[keep] if isinstance(v, np.ndarray) else [x for x, kk in zip(v, keep) if kk])
           for k, v in d.items()}
    print("\n== 3. Zero-shot LLM prior")
    header()
    adv = sub["corr"][:, iA] - sub["corr"][:, iV]
    inf_av = adv != 0
    for v in ("A", "B"):
        L = np.array([[rows[q][f"{v}_p_{c}"] for c in GATE] for q in sub["qids"]], dtype=np.float32)
        line(f"LLM {v} as is", hard_of(L, sub), sub, picks(L))
        W = cv_gate(np.log(L + EPS), sub)
        line(f"LLM {v} recalibrated (CV)", hard_of(W, sub), sub, picks(W))
        lean = L[:, iA] - L[:, iV]
        r = np.corrcoef(lean[inf_av], adv[inf_av])[0, 1]
        rng = np.random.default_rng(1)
        null = np.array([np.corrcoef(rng.permutation(lean[inf_av]), adv[inf_av])[0, 1]
                         for _ in range(2000)])
        p = (np.sum(np.abs(null) >= abs(r)) + 1) / 2001
        print(f"      does LLM {v}'s audio-vs-video lean predict where audio beats video? "
              f"r = {r:+.3f} on {inf_av.sum()} questions, p = {p:.3f}")


def main():
    res = Path(sys.argv[1] if len(sys.argv) > 1 else "qwen_siq2_scores_all.jsonl")
    llm = Path(sys.argv[2]) if len(sys.argv) > 2 else res.with_name("llm_gate_scores.jsonl")
    dev_file = res.with_name("gate_results_v2") / "dev_clips.txt"
    dev_clips = set(dev_file.read_text().split()) if dev_file.exists() else None
    torch.set_num_threads(4)

    d = load(res, dev_clips)
    print(f"{len(d['y'])} dev questions from {len(np.unique(d['vid']))} clips; "
          f"{int(d['informative'].sum())} informative")
    print(f"always 'both' {d['corr'][:, iB].mean():.1%}   oracle {d['corr'].max(1).mean():.1%}")
    print("hard = accuracy using the chosen condition's answer; hard-inf = same, on informative questions")

    clip_check(d)
    confidence_check(d)
    if llm.exists():
        llm_check(d, llm)
    else:
        print(f"\n== 3. LLM prior: {llm.name} not found yet (run 19_llm_gate.py on AWS)")


if __name__ == "__main__":
    main()
