"""
Step 19: zero-shot LLM gate. Ask a language model, before it sees any clip, which input would
help most to answer each Social-IQ question: the video without sound, the audio without
video, or both. Its probabilities over the three choices become gate weights. No training.

By default the LLM is Qwen3-Omni itself (text only), so the question is also "does the model
know what it needs?". Any chat model vLLM can run works with --model.

Two prompt versions, like the trained gates:
    A  question only
    B  question + the four answer options
Each is asked with the choices in two orders (video/audio/both and both/audio/video) and the
two are averaged, so a preference for whichever choice comes last or first cancels out.

Usage (on the AWS instance, in the vllm environment):
    python ~/19_llm_gate.py --results ~/results/qwen_siq2_scores_all.jsonl
Writes ~/results/llm_gate_scores.jsonl: one row per question with p_video, p_audio, p_both
for A and B. Evaluate it on your Mac with 20_diagnostics.py.
"""

import argparse
import json
import math
import os
from pathlib import Path

GATE = ["video", "audio", "both"]
DESC = {
    "video": "The video without sound (faces, gestures, actions, who is where)",
    "audio": "The audio without video (what people say, tone of voice, laughter)",
    "both": "Both together, because the answer needs what is seen and what is heard",
}
ORDERS = [["video", "audio", "both"], ["both", "audio", "video"]]

PROMPT = """You will answer a multiple-choice question about a one-minute video clip of people interacting. Before you see the clip, decide which part of it would help most to answer the question correctly.

Question: {question}
{answers}
Which input would help most?
{choices}

Give your answer as just a single integer: 1, 2, or 3."""


def build(question, answers, order, with_answers):
    ans = ""
    if with_answers:
        ans = "Answer options:\n" + "\n".join(f"- {a}" for a in answers) + "\n"
    choices = "\n".join(f"{i}. {DESC[c]}" for i, c in enumerate(order, 1))
    return PROMPT.format(question=question, answers=ans, choices=choices)


def read_digits(out):
    gen = out.outputs[0]
    pos = 0
    for i, tok_id in enumerate(gen.token_ids):
        cand = gen.logprobs[i].get(tok_id)
        if cand is not None and (cand.decoded_token or "").strip():
            pos = i
            break
    lp = {}
    for cand in gen.logprobs[pos].values():
        s = (cand.decoded_token or "").strip()
        if s in {"1", "2", "3"}:
            k = int(s)
            lp[k] = max(lp.get(k, -math.inf), cand.logprob)
    p = {k: math.exp(lp[k]) if k in lp else 0.0 for k in (1, 2, 3)}
    mass = sum(p.values())
    return ({k: v / mass for k, v in p.items()} if mass > 0 else {1: 1 / 3, 2: 1 / 3, 3: 1 / 3}), mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(Path.home() / "results" / "qwen_siq2_scores_all.jsonl"))
    ap.add_argument("--model", default=os.environ.get("QWEN_MODEL_DIR",
                    str(Path.home() / "models" / "Qwen3-Omni-30B-A3B-Instruct")))
    ap.add_argument("--tp", type=int, default=1)
    args = ap.parse_args()

    qs = {}
    for line in open(args.results):
        r = json.loads(line)
        if r.get("status", "ok") == "ok" and r["qid"] not in qs:
            qs[r["qid"]] = (r["question"], r["answers"])
    qids = sorted(qs)
    print(f"{len(qids)} questions")

    jobs = []   # (qid, version, order)
    convs = []
    for q in qids:
        question, answers = qs[q]
        for version, with_ans in (("A", False), ("B", True)):
            for order in ORDERS:
                jobs.append((q, version, order))
                convs.append([{"role": "user", "content": build(question, answers, order, with_ans)}])

    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, tensor_parallel_size=args.tp, trust_remote_code=True,
              max_model_len=4096, gpu_memory_utilization=0.90, seed=0,
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0})
    params = SamplingParams(max_tokens=4, temperature=0.0, logprobs=20)
    outs = llm.chat(convs, params, use_tqdm=True)

    acc = {}    # (qid, version) -> summed probs per condition, and digit mass
    for (q, version, order), out in zip(jobs, outs):
        p, mass = read_digits(out)
        a = acc.setdefault((q, version), {"video": 0.0, "audio": 0.0, "both": 0.0, "mass": 0.0})
        for i, c in enumerate(order, 1):
            a[c] += p[i] / len(ORDERS)
        a["mass"] += mass / len(ORDERS)

    out_path = Path(args.results).with_name("llm_gate_scores.jsonl")
    with open(out_path, "w") as f:
        for q in qids:
            row = {"qid": q}
            for v in ("A", "B"):
                a = acc[(q, v)]
                row.update({f"{v}_p_{c}": round(a[c], 5) for c in GATE})
                row[f"{v}_digit_mass"] = round(a["mass"], 4)
            f.write(json.dumps(row) + "\n")

    for v in ("A", "B"):
        rows = [acc[(q, v)] for q in qids]
        mean = {c: sum(r[c] for r in rows) / len(rows) for c in GATE}
        top = {c: sum(max(GATE, key=lambda k: r[k]) == c for r in rows) / len(rows) for c in GATE}
        mass = sum(r["mass"] for r in rows) / len(rows)
        print(f"Version {v}: mean weight " + ", ".join(f"{c} {mean[c]:.2f}" for c in GATE)
              + " | top choice " + ", ".join(f"{c} {top[c]:.0%}" for c in GATE)
              + f" | digit mass {mass:.2f}")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
