"""
Step 16: how much room is there for a question-conditioned modality gate on Social-IQ 2.0?

Reads the scores from 14_score_qwen_siq2.py and reports:
  1. accuracy per condition, with 95% intervals
  2. headroom: how often a single modality (video or audio) is right when "both" is wrong,
     and the oracle accuracy of always picking the right condition per question
  3. simple baselines the gate has to beat: always "both", and averaging the three
     conditions' answer probabilities with no question information
  4. the same numbers broken down by question type (why / how-feel / how / what / ...)

Uses only the standard library, so it runs anywhere:
    python 16_headroom.py qwen_siq2_scores_all.jsonl
Also writes headroom_by_type.csv next to the input file.
"""

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

GATE_CHOICES = ["video", "audio", "both"]   # what the gate chooses between
ALL_CONDS = ["blind"] + GATE_CHOICES
N_OPT = 4


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def qtype(q):
    w = q.lower().split()
    if not w:
        return "other"
    first = w[0]
    if first == "how" and any(t.startswith("feel") for t in w):
        return "how (feel)"
    if first in {"why", "how", "what", "who", "where", "when", "which"}:
        return first
    return "yes/no & other"


def load(path):
    by_q = defaultdict(dict)
    meta = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("status", "ok") != "ok":
            continue
        by_q[r["qid"]][r["condition"]] = r
        meta[r["qid"]] = r
    # keep questions scored under every condition
    full = {q: c for q, c in by_q.items() if all(k in c for k in ALL_CONDS)}
    return full, meta


def probs(r):
    return [r[f"p_{k}"] for k in range(1, N_OPT + 1)]


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i]) + 1


def stats(qs, data):
    n = len(qs)
    out = {"n": n}
    for c in ALL_CONDS:
        out[f"acc_{c}"] = sum(data[q][c]["is_correct"] for q in qs) / n if n else float("nan")
    both_wrong_single_right = sum(
        1 for q in qs
        if not data[q]["both"]["is_correct"]
        and (data[q]["video"]["is_correct"] or data[q]["audio"]["is_correct"]))
    both_right_singles_wrong = sum(
        1 for q in qs
        if data[q]["both"]["is_correct"]
        and not data[q]["video"]["is_correct"] and not data[q]["audio"]["is_correct"])
    oracle = sum(1 for q in qs if any(data[q][c]["is_correct"] for c in GATE_CHOICES))
    avg = 0
    for q in qs:
        p = [sum(x) / 3 for x in zip(*(probs(data[q][c]) for c in GATE_CHOICES))]
        avg += int(argmax(p) == data[q]["both"]["correct"])
    out.update({
        "headroom": both_wrong_single_right / n if n else float("nan"),
        "both_only": both_right_singles_wrong / n if n else float("nan"),
        "oracle": oracle / n if n else float("nan"),
        "avg3": avg / n if n else float("nan"),
    })
    return out, both_wrong_single_right, oracle


def main():
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "qwen_siq2_scores_all.jsonl")
    data, meta = load(path)
    qs = sorted(data)
    vids = {meta[q]["vid"] for q in qs}
    print(f"\n{len(qs)} questions from {len(vids)} clips scored under all four conditions ({path.name})")

    print("\n== 1. Accuracy per condition (95% interval)")
    for c in ALL_CONDS:
        k = sum(data[q][c]["is_correct"] for q in qs)
        lo, hi = wilson(k, len(qs))
        print(f"  {c:<6} {k / len(qs):6.1%}   [{lo:.1%}, {hi:.1%}]")
    print("  chance 25.0%")

    s, k_head, k_oracle = stats(qs, data)
    print("\n== 2. Headroom for a gate choosing among video / audio / both")
    print(f"  'both' wrong, but video or audio right:  {s['headroom']:6.1%}  ({k_head} questions)")
    print(f"  'both' right, but video and audio wrong:  {s['both_only']:6.1%}")
    print(f"  oracle (best condition per question):     {s['oracle']:6.1%}  "
          f"vs always 'both' {s['acc_both']:.1%}  -> ceiling gain {s['oracle'] - s['acc_both']:+.1%}")

    print("\n== 3. Baselines the gate has to beat (no question information)")
    print(f"  always 'both':                            {s['acc_both']:6.1%}")
    print(f"  average of video, audio, both probabilities: {s['avg3']:6.1%}")
    best_fixed = max(GATE_CHOICES, key=lambda c: s[f"acc_{c}"])
    print(f"  best single fixed choice ('{best_fixed}'):         {s[f'acc_{best_fixed}']:6.1%}")

    print("\n== 4. By question type")
    groups = defaultdict(list)
    for q in qs:
        groups[qtype(meta[q]["question"])].append(q)
    hdr = f"  {'type':<15} {'n':>5} {'blind':>6} {'video':>6} {'audio':>6} {'both':>6} {'oracle':>7} {'headroom':>9}"
    print(hdr)
    rows = []
    for t, g in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        st, _, _ = stats(g, data)
        rows.append({"type": t, **st})
        print(f"  {t:<15} {st['n']:>5} {st['acc_blind']:>6.1%} {st['acc_video']:>6.1%} "
              f"{st['acc_audio']:>6.1%} {st['acc_both']:>6.1%} {st['oracle']:>7.1%} {st['headroom']:>9.1%}")
    print("  (types with small n are noisy; treat them as hints, not findings)")

    out = path.with_name("headroom_by_type.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
