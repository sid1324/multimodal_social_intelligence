"""
Step 21: pull concrete success and failure examples for the report.

Prints a few real Social-IQ 2.0 questions for each case, with the model's probability of the
correct answer under every condition, so you can pick 1-3 for the discussion:

  A. Audio alone right, video and both wrong   (headroom a router would need to catch)
  B. Both right, video and audio alone wrong   (the fused run succeeds where neither does)
  C. LLM prior says "video", but audio is right and video is wrong   (the prior points the wrong way)
  D. Blind already right with high confidence  (answer-option bias, no clip needed)

Each example shows a YouTube link so you can check the clip yourself before using it.
If a Nemotron results file is given, it also says whether Nemotron shows the same pattern,
which makes an example more convincing.

Usage (Mac, from ~/Downloads):
    python 21_examples.py qwen_siq2_scores_all.jsonl \
        --nemotron nemotron/nemotron_siq2_scores_all.jsonl --llm llm_gate_scores.jsonl
"""

import argparse
import json
from collections import defaultdict

CONDS = ["blind", "video", "audio", "both"]


def load(path):
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        if r.get("status", "ok") == "ok":
            by[r["qid"]][r["condition"]] = r
    return {q: c for q, c in by.items() if all(k in c for k in CONDS)}


def p_correct(r):
    return r[f"p_{r['correct']}"]


def right(r):
    return r["pred"] == r["correct"]


def qtype(q):
    w = q.lower().split()
    if not w:
        return "other"
    if w[0] == "how" and any(t.startswith("feel") for t in w):
        return "how (feel)"
    return w[0] if w[0] in {"why", "how", "what", "who", "where", "when", "which"} else "yes/no & other"


def show(qid, c, nemo, llm, tag):
    r = c["both"]
    print(f"\n  [{tag}] {qid}   type: {qtype(r['question'])}   clip: https://www.youtube.com/watch?v={r['vid']}")
    print(f"  Q: {r['question']}")
    for i, a in enumerate(r["answers"], 1):
        mark = "  <- correct" if i == r["correct"] else ""
        print(f"     {i}. {a}{mark}")
    print("  Qwen   P(correct) / pick: " + "   ".join(
        f"{k} {p_correct(c[k]):.2f}/{c[k]['pred']}" for k in CONDS))
    if nemo is not None and qid in nemo:
        n = nemo[qid]
        print("  Nemo   P(correct) / pick: " + "   ".join(
            f"{k} {p_correct(n[k]):.2f}/{n[k]['pred']}" for k in CONDS))
    if llm is not None and qid in llm:
        L = llm[qid]
        print(f"  LLM prior (B): video {L['B_p_video']:.2f}  audio {L['B_p_audio']:.2f}  both {L['B_p_both']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--nemotron", default=None)
    ap.add_argument("--llm", default=None)
    ap.add_argument("-n", type=int, default=4, help="examples per case")
    args = ap.parse_args()

    qwen = load(args.results)
    nemo = load(args.nemotron) if args.nemotron else None
    llm = None
    if args.llm:
        llm = {json.loads(l)["qid"]: json.loads(l) for l in open(args.llm)}
    print(f"{len(qwen)} Qwen questions loaded" + (f", {len(nemo)} Nemotron" if nemo else "")
          + (f", {len(llm)} LLM-prior rows" if llm else ""))

    def same_in_nemo(qid, test):
        return nemo is not None and qid in nemo and test(nemo[qid])

    # A: audio uniquely right
    def is_a(c):
        return right(c["audio"]) and not right(c["video"]) and not right(c["both"])
    A = [q for q, c in qwen.items() if is_a(c)]
    A.sort(key=lambda q: (-same_in_nemo(q, is_a), -(p_correct(qwen[q]["audio"]) - p_correct(qwen[q]["both"]))))
    print(f"\n=== A. Audio alone right, video and both wrong ({len(A)} questions; "
          f"{sum(same_in_nemo(q, is_a) for q in A)} also in Nemotron)")
    for q in A[:args.n]:
        show(q, qwen[q], nemo, llm, "A" + (", Nemotron agrees" if same_in_nemo(q, is_a) else ""))

    # B: fusion succeeds where neither modality does
    def is_b(c):
        return right(c["both"]) and not right(c["video"]) and not right(c["audio"])
    B = [q for q, c in qwen.items() if is_b(c)]
    B.sort(key=lambda q: (-same_in_nemo(q, is_b), -p_correct(qwen[q]["both"])))
    print(f"\n=== B. Both right, video and audio alone wrong ({len(B)} questions; "
          f"{sum(same_in_nemo(q, is_b) for q in B)} also in Nemotron)")
    for q in B[:args.n]:
        show(q, qwen[q], nemo, llm, "B" + (", Nemotron agrees" if same_in_nemo(q, is_b) else ""))

    # C: LLM prior leans video, but audio wins
    if llm is not None:
        C = [q for q, c in qwen.items() if q in llm and right(c["audio"]) and not right(c["video"])
             and llm[q]["B_p_video"] > llm[q]["B_p_audio"]]
        C.sort(key=lambda q: -(llm[q]["B_p_video"] - llm[q]["B_p_audio"]))
        print(f"\n=== C. LLM prior says video, but audio is right and video is wrong ({len(C)} questions)")
        for q in C[:args.n]:
            show(q, qwen[q], nemo, llm, "C")

    # D: answer-option bias
    def is_d(c):
        return right(c["blind"]) and p_correct(c["blind"]) >= 0.9
    D = [q for q, c in qwen.items() if is_d(c)]
    D.sort(key=lambda q: (-same_in_nemo(q, is_d), -p_correct(qwen[q]["blind"])))
    print(f"\n=== D. Blind already right with P >= 0.9, no clip needed ({len(D)} questions, "
          f"{len(D) / len(qwen):.0%} of all)")
    for q in D[:args.n]:
        show(q, qwen[q], nemo, llm, "D")

    print("\nBefore using an example, open the clip link and check the answer makes sense.")


if __name__ == "__main__":
    main()
