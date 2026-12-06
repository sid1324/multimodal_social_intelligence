"""
Step 17: train question-conditioned modality gates on the saved Qwen3-Omni scores.

Qwen is not run again. Each question already has Qwen's answer probabilities under three
conditions (video, audio, both). A gate reads text about the question and outputs soft weights
over the three conditions; the final answer mixes the three probability vectors with those
weights. Training minimizes the negative log-probability of the correct answer.

Models compared (same mixing, same training, only the input differs):
    fixed    one set of weights for every question (no input) - the key control
    gate_A   question text only
    gate_B   question + the four answer options
Baselines with no training: always "both", equal average of the three, and the oracle.

Evaluation:
    main      5-fold cross-validation grouped by clip (a clip is never in train and test),
              so every question is tested once by a gate that never saw its clip
    official  train on the train split, test on the val split
For each gate: soft accuracy (mixed answer), hard accuracy (use only the highest-weight
condition), NLL, and the accuracy difference vs "both" and vs "fixed" with a 95% bootstrap
interval over clips.

Runs on a laptop CPU in a few minutes:
    pip install torch sentence-transformers numpy
    python 17_train_gate.py qwen_siq2_scores_all.jsonl

Writes gate_results/ next to the input: summary.json, per-question predictions, and mean gate
weights by question type.
"""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

GATE = ["video", "audio", "both"]
N_OPT = 4
EPS = 1e-6


def qtype(q):
    w = q.lower().split()
    if not w:
        return "other"
    if w[0] == "how" and any(t.startswith("feel") for t in w):
        return "how (feel)"
    if w[0] in {"why", "how", "what", "who", "where", "when", "which"}:
        return w[0]
    return "yes/no & other"


# ---------------------------------------------------------------- data

def load(path):
    by, meta = defaultdict(dict), {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status", "ok") != "ok":
            continue
        by[r["qid"]][r["condition"]] = r
        meta[r["qid"]] = r
    qids = sorted(q for q, c in by.items() if all(k in c for k in GATE))
    P = np.array([[[by[q][c][f"p_{k}"] for k in range(1, N_OPT + 1)] for c in GATE] for q in qids],
                 dtype=np.float32)                                   # n x 3 x 4
    P = P / np.clip(P.sum(-1, keepdims=True), EPS, None)
    y = np.array([meta[q]["correct"] - 1 for q in qids])
    d = {
        "qids": qids, "P": P, "y": y,
        "vid": np.array([meta[q]["vid"] for q in qids]),
        "split": np.array([meta[q]["split"] for q in qids]),
        "question": [meta[q]["question"] for q in qids],
        "answers": [meta[q]["answers"] for q in qids],
    }
    d["qtype"] = np.array([qtype(q) for q in d["question"]])
    return d


def embed(texts, model_name, cache_dir):
    key = hashlib.md5((model_name + "\n" + "\n".join(texts)).encode()).hexdigest()[:12]
    path = cache_dir / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device="cpu")
    E = m.encode(texts, batch_size=64, show_progress_bar=True, normalize_embeddings=True)
    E = np.asarray(E, dtype=np.float32)
    np.save(path, E)
    return E


# ---------------------------------------------------------------- model

class Gate(nn.Module):
    def __init__(self, d, hidden=64, drop=0.3):
        super().__init__()
        self.fixed = d == 0
        if self.fixed:
            self.logits = nn.Parameter(torch.zeros(len(GATE)))
        else:
            self.net = nn.Sequential(nn.Dropout(drop), nn.Linear(d, hidden), nn.ReLU(),
                                     nn.Dropout(drop), nn.Linear(hidden, len(GATE)))

    def forward(self, X):
        if self.fixed:
            return self.logits.expand(X.shape[0], -1)
        return self.net(X)


def nll(logits, P, y):
    w = torch.softmax(logits, -1)
    mix = (w.unsqueeze(-1) * P).sum(1)
    return -torch.log(mix[torch.arange(len(y)), y].clamp_min(EPS)).mean()


def train_one(X, P, y, tr, va, seed, epochs=400, patience=40):
    torch.manual_seed(seed)
    Xt, Pt, yt = torch.tensor(X), torch.tensor(P), torch.tensor(y)
    model = Gate(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        loss = nll(model(Xt[tr]), Pt[tr], yt[tr])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = nll(model(Xt[va]), Pt[va], yt[va]).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def fit_predict(X, P, y, vid, train_idx, test_idx, seeds, rng):
    """Train on train_idx (holding out 15% of its clips for early stopping), return weights for test_idx."""
    clips = np.unique(vid[train_idx])
    rng.shuffle(clips)
    inner_val = set(clips[: max(1, int(0.15 * len(clips)))])
    va = np.array([i for i in train_idx if vid[i] in inner_val])
    tr = np.array([i for i in train_idx if vid[i] not in inner_val])
    W = np.zeros((len(test_idx), len(GATE)), dtype=np.float32)
    for s in seeds:
        m = train_one(X, P, y, tr, va, s)
        with torch.no_grad():
            W += torch.softmax(m(torch.tensor(X[test_idx])), -1).numpy()
    return W / len(seeds)


# ---------------------------------------------------------------- evaluation

def scores(W, P, y):
    mix = (W[..., None] * P).sum(1)
    soft_correct = (mix.argmax(1) == y).astype(float)
    hard = P[np.arange(len(y)), W.argmax(1)]
    hard_correct = (hard.argmax(1) == y).astype(float)
    nll_ = -np.log(np.clip(mix[np.arange(len(y)), y], EPS, None)).mean()
    return soft_correct, hard_correct, nll_


def boot_diff(a, b, vid, n=2000, seed=0):
    """Mean accuracy difference a - b, with a 95% bootstrap interval resampling clips."""
    clips, inv = np.unique(vid, return_inverse=True)
    sd = np.bincount(inv, weights=a - b, minlength=len(clips))
    cnt = np.bincount(inv, minlength=len(clips))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(clips), size=(n, len(clips)))
    diffs = sd[idx].sum(1) / cnt[idx].sum(1)
    return (a - b).mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def report(title, W_by, P, y, vid):
    n = len(y)
    both_c = (P[:, GATE.index("both")].argmax(1) == y).astype(float)
    avg_c = (P.mean(1).argmax(1) == y).astype(float)
    oracle_c = (P.argmax(2) == y[:, None]).any(1).astype(float)
    print(f"\n=== {title}: {n} test questions from {len(np.unique(vid))} clips")
    print(f"  always 'both' {both_c.mean():.1%}   equal average {avg_c.mean():.1%}   "
          f"oracle {oracle_c.mean():.1%}")
    print(f"  {'model':<8} {'soft acc':>9} {'hard acc':>9} {'NLL':>7}   "
          f"{'vs both [95% CI]':>24}   {'vs fixed [95% CI]':>24}")
    out = {"n": n, "both": both_c.mean(), "avg3": avg_c.mean(), "oracle": oracle_c.mean()}
    fixed_soft = scores(W_by["fixed"], P, y)[0]
    for name, W in W_by.items():
        soft, hard, l = scores(W, P, y)
        d1, lo1, hi1 = boot_diff(soft, both_c, vid)
        row = f"  {name:<8} {soft.mean():>9.1%} {hard.mean():>9.1%} {l:>7.3f}   " \
              f"{d1:>+7.1%} [{lo1:+.1%}, {hi1:+.1%}]"
        res = {"soft": soft.mean(), "hard": hard.mean(), "nll": float(l),
               "vs_both": [d1, lo1, hi1]}
        if name != "fixed":
            d2, lo2, hi2 = boot_diff(soft, fixed_soft, vid)
            row += f"   {d2:>+7.1%} [{lo2:+.1%}, {hi2:+.1%}]"
            res["vs_fixed"] = [d2, lo2, hi2]
        print(row)
        out[name] = res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="qwen_siq2_scores_all.jsonl")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    path = Path(args.results)
    outdir = path.with_name("gate_results")
    outdir.mkdir(exist_ok=True)
    torch.set_num_threads(4)

    d = load(path)
    P, y, vid = d["P"], d["y"], d["vid"]
    n = len(y)
    print(f"{n} questions from {len(np.unique(vid))} clips")

    print("Embedding question text (cached after the first run)...")
    text_A = d["question"]
    text_B = [q + " Answers: " + " | ".join(a) for q, a in zip(d["question"], d["answers"])]
    X = {"fixed": np.zeros((n, 0), dtype=np.float32),
         "gate_A": embed(text_A, args.embedder, outdir),
         "gate_B": embed(text_B, args.embedder, outdir)}
    seeds = list(range(args.seeds))

    # main: grouped k-fold over clips
    rng = np.random.default_rng(0)
    clips = np.unique(vid)
    rng.shuffle(clips)
    fold_of = {c: i % args.folds for i, c in enumerate(clips)}
    fold = np.array([fold_of[v] for v in vid])
    W_cv = {m: np.zeros((n, len(GATE)), dtype=np.float32) for m in X}
    for k in range(args.folds):
        te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
        for m in X:
            W_cv[m][te] = fit_predict(X[m], P, y, vid, tr, te, seeds, np.random.default_rng(k))
        print(f"  fold {k + 1}/{args.folds} done")
    summary = {"cv": report(f"{args.folds}-fold CV grouped by clip (main result)", W_cv, P, y, vid)}

    # official: train split -> val split
    tr, te = np.where(d["split"] == "train")[0], np.where(d["split"] == "val")[0]
    if len(tr) and len(te):
        W_off = {m: fit_predict(X[m], P, y, vid, tr, te, seeds, np.random.default_rng(99)) for m in X}
        summary["official"] = report("Official split (train -> val)", W_off, P[te], y[te], vid[te])

    # what the gate does: mean weights and hard picks by question type (CV predictions)
    print("\n=== What gate_B does, by question type (CV): mean weight, and share of hard picks")
    print(f"  {'type':<15} {'n':>5}   " + "  ".join(f"w_{c:<6}" for c in GATE) + "   "
          + "  ".join(f"pick_{c:<6}" for c in GATE))
    by_type = []
    for t in sorted(set(d["qtype"]), key=lambda t: -(d["qtype"] == t).sum()):
        idx = d["qtype"] == t
        if idx.sum() < 30:
            continue
        w = W_cv["gate_B"][idx].mean(0)
        picks = np.bincount(W_cv["gate_B"][idx].argmax(1), minlength=len(GATE)) / idx.sum()
        by_type.append({"type": t, "n": int(idx.sum()),
                        **{f"w_{c}": float(w[i]) for i, c in enumerate(GATE)},
                        **{f"pick_{c}": float(picks[i]) for i, c in enumerate(GATE)}})
        print(f"  {t:<15} {idx.sum():>5}   " + "  ".join(f"{x:>8.2f}" for x in w) + "   "
              + "  ".join(f"{x:>10.0%}" for x in picks))

    with open(outdir / "gate_weights_by_type.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(by_type[0].keys()))
        wr.writeheader()
        wr.writerows(by_type)
    with open(outdir / "cv_predictions.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["qid", "vid", "split", "qtype", "correct"]
                    + [f"{m}_w_{c}" for m in W_cv for c in GATE])
        for i in range(n):
            wr.writerow([d["qids"][i], vid[i], d["split"][i], d["qtype"][i], y[i] + 1]
                        + [round(float(x), 4) for m in W_cv for x in W_cv[m][i]])
    with open(outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nWrote {outdir}/summary.json, cv_predictions.csv, gate_weights_by_type.csv")


if __name__ == "__main__":
    main()
