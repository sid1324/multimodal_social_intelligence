"""
Step 18: gate v2 - learn only from questions where the conditions disagree, try a stronger
question encoder, and keep an untouched final test set.

What changed from 17_train_gate.py
  1. Training target. On most questions video, audio and both are all right (or all wrong),
     so there is nothing to learn about which modality to trust. v2 trains only on the
     "informative" questions, where at least one condition is right and at least one is wrong,
     with a loss that directly rewards putting weight on the conditions that were right:
         loss = -log( sum over conditions of weight * [that condition was right] )
     (--loss mix switches back to the v1 mixture loss, with informative questions upweighted.)
  2. Encoders. Each gate is trained with MiniLM (small) and BGE-large (stronger).
  3. Honest testing. The clips scored so far are frozen as the development set. All tuning
     uses grouped cross-validation inside it. Clips scored later (the ones still downloading)
     form the final test set, used once, at the end, with --final-test.

Usage (Mac terminal, from the folder with the results file):
    python 18_train_gate_v2.py qwen_siq2_scores_all.jsonl --freeze-dev   # once, now
    python 18_train_gate_v2.py qwen_siq2_scores_all.jsonl                # develop (CV on dev clips)
    python 18_train_gate_v2.py qwen_siq2_scores_all.jsonl --final-test   # once, after the last rescore

Comparisons use hard accuracy (answer from the highest-weight condition), since that is what
the v2 loss optimizes; soft accuracy is shown too. "Informative" accuracy is measured only on
questions where the conditions disagree, which is where a gate can make a difference.
"""

import argparse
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
ENCODERS = {"mini": "sentence-transformers/all-MiniLM-L6-v2",
            "bge": "BAAI/bge-large-en-v1.5"}


# ---------------------------------------------------------------- data

def load(path, keep_clips=None, drop_clips=None):
    by, meta = defaultdict(dict), {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status", "ok") != "ok":
            continue
        by[r["qid"]][r["condition"]] = r
        meta[r["qid"]] = r
    qids = sorted(q for q, c in by.items() if all(k in c for k in GATE))
    if keep_clips is not None:
        qids = [q for q in qids if meta[q]["vid"] in keep_clips]
    if drop_clips is not None:
        qids = [q for q in qids if meta[q]["vid"] not in drop_clips]
    P = np.array([[[by[q][c][f"p_{k}"] for k in range(1, N_OPT + 1)] for c in GATE] for q in qids],
                 dtype=np.float32).reshape(len(qids), len(GATE), N_OPT)
    P = P / np.clip(P.sum(-1, keepdims=True), EPS, None)
    y = np.array([meta[q]["correct"] - 1 for q in qids], dtype=int)
    corr = (P.argmax(2) == y[:, None]).astype(np.float32)          # n x 3: was each condition right
    return {"qids": qids, "P": P, "y": y, "corr": corr,
            "informative": (corr.sum(1) > 0) & (corr.sum(1) < len(GATE)),
            "vid": np.array([meta[q]["vid"] for q in qids]),
            "split": np.array([meta[q]["split"] for q in qids]),
            "question": [meta[q]["question"] for q in qids],
            "answers": [meta[q]["answers"] for q in qids]}


def embed(texts, model_name, cache_dir):
    key = hashlib.md5((model_name + "\n" + "\n".join(texts)).encode()).hexdigest()[:12]
    path = cache_dir / f"emb_{key}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(model_name, device="cpu")
    E = np.asarray(m.encode(texts, batch_size=32, show_progress_bar=True,
                            normalize_embeddings=True), dtype=np.float32)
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
        return self.logits.expand(X.shape[0], -1) if self.fixed else self.net(X)


def loss_fn(kind, logits, P, y, corr, informative):
    w = torch.softmax(logits, -1)
    if kind == "pick":   # reward weight on the conditions that were right; informative rows only
        m = informative
        return -torch.log((w[m] * corr[m]).sum(1).clamp_min(EPS)).mean()
    mix = (w.unsqueeze(-1) * P).sum(1)                       # "mix": v1 loss, informative x10
    per = -torch.log(mix[torch.arange(len(y)), y].clamp_min(EPS))
    wt = torch.where(informative, 1.0, 0.1)
    return (per * wt).sum() / wt.sum()


def train_one(kind, X, d, tr, va, seed, epochs=500, patience=50):
    torch.manual_seed(seed)
    T = {k: torch.tensor(d[k]) for k in ["P", "y", "corr", "informative"]}
    Xt = torch.tensor(X)
    model = Gate(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)

    def L(idx):
        return loss_fn(kind, model(Xt[idx]), T["P"][idx], T["y"][idx], T["corr"][idx], T["informative"][idx])

    best, state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        L(tr).backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            v = L(va).item()
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    model.eval()
    return model


def fit_predict(kind, X, d, train_idx, test_X, seeds, rng):
    vid = d["vid"]
    clips = np.unique(vid[train_idx])
    rng.shuffle(clips)
    inner = set(clips[: max(1, int(0.15 * len(clips)))])
    va = np.array([i for i in train_idx if vid[i] in inner])
    tr = np.array([i for i in train_idx if vid[i] not in inner])
    W = np.zeros((len(test_X), len(GATE)), dtype=np.float32)
    for s in seeds:
        m = train_one(kind, X, d, tr, va, s)
        with torch.no_grad():
            W += torch.softmax(m(torch.tensor(test_X)), -1).numpy()
    return W / len(seeds)


# ---------------------------------------------------------------- evaluation

def boot_diff(a, b, vid, n=2000, seed=0):
    clips, inv = np.unique(vid, return_inverse=True)
    sd = np.bincount(inv, weights=a - b, minlength=len(clips))
    cnt = np.bincount(inv, minlength=len(clips))
    idx = np.random.default_rng(seed).integers(0, len(clips), size=(n, len(clips)))
    diffs = sd[idx].sum(1) / cnt[idx].sum(1)
    return (a - b).mean(), np.percentile(diffs, 2.5), np.percentile(diffs, 97.5)


def report(title, W_by, d):
    P, y, corr, inf, vid = d["P"], d["y"], d["corr"], d["informative"], d["vid"]
    n, n_inf = len(y), int(inf.sum())
    both = corr[:, GATE.index("both")]
    print(f"\n=== {title}: {n} questions from {len(np.unique(vid))} clips; "
          f"{n_inf} informative ({n_inf / n:.0%})")
    print(f"  always 'both' {both.mean():.1%} (informative {both[inf].mean():.1%})   "
          f"oracle {corr.max(1).mean():.1%}")
    print(f"  {'model':<10} {'soft':>6} {'hard':>6} {'hard-inf':>9}   "
          f"{'hard vs both [95% CI]':>24}   {'hard vs fixed [95% CI]':>24}")
    fixed_hard = corr[np.arange(n), W_by["fixed"].argmax(1)]
    out = {}
    for name, W in W_by.items():
        soft = ((W[..., None] * P).sum(1).argmax(1) == y).astype(float)
        hard = corr[np.arange(n), W.argmax(1)]
        d1 = boot_diff(hard, both, vid)
        row = (f"  {name:<10} {soft.mean():>6.1%} {hard.mean():>6.1%} {hard[inf].mean():>9.1%}   "
               f"{d1[0]:>+7.1%} [{d1[1]:+.1%}, {d1[2]:+.1%}]")
        res = {"soft": soft.mean(), "hard": hard.mean(), "hard_informative": hard[inf].mean(),
               "hard_vs_both": list(d1)}
        if name != "fixed":
            d2 = boot_diff(hard, fixed_hard, vid)
            row += f"   {d2[0]:>+7.1%} [{d2[1]:+.1%}, {d2[2]:+.1%}]"
            res["hard_vs_fixed"] = list(d2)
        pick = np.bincount(W.argmax(1), minlength=len(GATE)) / n
        row += "   picks " + "/".join(f"{p:.0%}" for p in pick)
        print(row)
        out[name] = res
    print("  picks = share of questions where video/audio/both got the highest weight")
    return out


def features(d, outdir):
    text_A = d["question"]
    text_B = [q + " Answers: " + " | ".join(a) for q, a in zip(d["question"], d["answers"])]
    X = {"fixed": np.zeros((len(text_A), 0), dtype=np.float32)}
    for enc, name in ENCODERS.items():
        print(f"Embedding with {enc} (cached after the first run)...")
        X[f"A_{enc}"] = embed(text_A, name, outdir)
        X[f"B_{enc}"] = embed(text_B, name, outdir)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="qwen_siq2_scores_all.jsonl")
    ap.add_argument("--freeze-dev", action="store_true", help="save the current clips as the dev set")
    ap.add_argument("--final-test", action="store_true", help="train on dev, test on new clips (once)")
    ap.add_argument("--loss", choices=["pick", "mix"], default="pick")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()

    path = Path(args.results)
    outdir = path.with_name("gate_results_v2")
    outdir.mkdir(exist_ok=True)
    dev_file = outdir / "dev_clips.txt"
    torch.set_num_threads(4)

    if args.freeze_dev:
        if dev_file.exists():
            raise SystemExit(f"{dev_file} already exists; delete it only if you really mean to redo the split")
        clips = sorted(set(load(path)["vid"]))
        dev_file.write_text("\n".join(clips) + "\n")
        print(f"Froze {len(clips)} clips as the development set -> {dev_file}")
        return
    if not dev_file.exists():
        raise SystemExit("Run with --freeze-dev first, before scoring any new clips.")
    dev_clips = set(dev_file.read_text().split())
    seeds = list(range(args.seeds))

    dev = load(path, keep_clips=dev_clips)
    Xdev = features(dev, outdir)

    if not args.final_test:
        rng = np.random.default_rng(0)
        clips = np.unique(dev["vid"])
        rng.shuffle(clips)
        fold_of = {c: i % args.folds for i, c in enumerate(clips)}
        fold = np.array([fold_of[v] for v in dev["vid"]])
        W = {m: np.zeros((len(fold), len(GATE)), dtype=np.float32) for m in Xdev}
        for k in range(args.folds):
            te, tr = np.where(fold == k)[0], np.where(fold != k)[0]
            for m, X in Xdev.items():
                W[m][te] = fit_predict(args.loss, X, dev, tr, X[te], seeds, np.random.default_rng(k))
            print(f"  fold {k + 1}/{args.folds} done")
        res = report(f"DEV: {args.folds}-fold CV grouped by clip, loss={args.loss}", W, dev)
        (outdir / f"dev_cv_{args.loss}.json").write_text(json.dumps(res, indent=2, default=float))
        print(f"\nWrote {outdir}/dev_cv_{args.loss}.json")
        return

    test = load(path, drop_clips=dev_clips)
    if len(test["y"]) == 0:
        raise SystemExit("No new clips in the results file yet. Rescore after the download finishes.")
    print(f"\nFINAL TEST: training on all {len(dev['y'])} dev questions, testing on "
          f"{len(test['y'])} new questions. Run this once; don't tune after seeing it.")
    Xtest = features(test, outdir)
    W = {m: fit_predict(args.loss, Xdev[m], dev, np.arange(len(dev["y"])), Xtest[m], seeds,
                        np.random.default_rng(7)) for m in Xdev}
    res = report(f"FINAL TEST on new clips, loss={args.loss}", W, test)
    (outdir / f"final_test_{args.loss}.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"\nWrote {outdir}/final_test_{args.loss}.json")


if __name__ == "__main__":
    main()
