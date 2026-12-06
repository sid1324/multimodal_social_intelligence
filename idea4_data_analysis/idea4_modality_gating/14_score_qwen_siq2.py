"""
Step 14: score Social-IQ 2.0 questions with an omni model (Qwen3-Omni by default) under four input conditions.

Same design as 11_score_mimo.py (EgoNormia), adapted for Social-IQ 2.0:
  - 60 s clips instead of 5 s, so 32 frames (about one every 2 s) instead of 10
  - 4 answer options instead of 5, so digits 1-4 and chance is 25%
  - Qwen3-Omni-30B-A3B-Instruct instead of MiMo-V2.5 (no thinking mode, so no chat kwargs)
  - questions come from qa_train.json and qa_val.json (qa_test.json has no answers)

For each question and condition, Qwen answers with one option number (1-4), and we save the
probability it gives each number on its first answer token.

Conditions (only the attached inputs and the first sentence of the prompt change):
    blind   question and options only
    video   <vid>.mp4 as 32 frames (vLLM reads frames only, no sound)
    audio   <vid>.wav, no video
    both    video frames + audio

Usage (see 14_score_qwen_siq2.sbatch):
    python 14_score_qwen_siq2.py --subset pilot   # one question, then 24, with checks between
    python 14_score_qwen_siq2.py --subset all     # every question whose video and audio exist
    python 14_score_qwen_siq2.py                  # staged: one -> pilot -> all in one job

Other models: --model <dir> --tag <name> (results go to results/<name>_siq2_scores_*.jsonl),
and --no-thinking for reasoning models (e.g. Nemotron 3 Nano Omni) so the first token is the answer:
    python 14_score_qwen_siq2.py --model ~/models/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 \
        --tag nemotron --no-thinking --subset staged --tp 1

Checks between stages: under 5% errors, mean digit mass >= 0.8 (Qwen answers with a number),
and video/audio prompts much longer than blind ones (the media actually reached the model).

Results go to results/qwen_siq2_scores_<subset>.jsonl, written after every batch. Finished
(qid, condition) pairs are skipped on restart, so rerunning picks up where it stopped, including
questions whose videos finished downloading after the last run. Each row keeps the question
and answer text so the question-conditioned gate can train from this file alone.
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

W = "/work/hdd/bjuv/areddy4"
MODEL_DIR = os.environ.get("QWEN_MODEL_DIR", f"{W}/models/Qwen3-Omni-30B-A3B-Instruct")
SIQ2 = Path(os.environ.get("SIQ2_DIR", f"{W}/Social-IQ-2.0-Challenge/siq2"))
RESULTS = Path(os.environ.get("RESULTS_DIR", Path(__file__).resolve().parent / "results"))
# vLLM may only open local files under this folder
MEDIA_ROOT = os.environ.get("MEDIA_ROOT", W)

SPLITS = ["val", "train"]  # val first, so the pilot draws from val
CONDITIONS = ["blind", "video", "audio", "both"]
NUM_FRAMES = 32            # 60 s clip -> about 1 frame every 2 s
PILOT_N = 24
BATCH = 64                 # conversations per vLLM call; results are saved after each
TOP_LOGPROBS = 20
PROMPT_VERSION = "siq2_v1"
N_OPTIONS = 4
TAG = "qwen"               # results file prefix; set with --tag
CHAT_KW = None             # {"enable_thinking": False} with --no-thinking
DIGITS = {str(i) for i in range(1, N_OPTIONS + 1)}

# One parallel sentence names the inputs; everything after it is identical across conditions.
INPUT_SENTENCE = {
    "blind": "You are given a question about a social interaction in a one-minute video clip, "
             "but you are not given the video or its audio.",
    "video": "You are given a one-minute video clip of a social interaction, "
             "as video without sound.",
    "audio": "You are given a one-minute video clip of a social interaction, "
             "as an audio recording without video.",
    "both":  "You are given a one-minute video clip of a social interaction, "
             "as video with sound.",
}

# Parallel to the EgoNormia prompt: same answer instructions, 1-based indices, single integer.
TASK_TEXT = """{input_sentence}

Answer the question about the people in the clip by choosing the best of the four answers.

Question: {question}

Answers:
{options}

Structure your answer as a single integer, where the integer is the index of the answer in the list above. For example, if you think the correct answer is the first one in the list, output 1. The only possible integers are 1, 2, 3, or 4.

Give your answer as just a single integer."""


def load_items(subset):
    items, n_missing = [], 0
    for split in SPLITS:
        with open(SIQ2 / "qa" / f"qa_{split}.json") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                q = json.loads(line)
                vid = q["vid_name"]
                video = SIQ2 / "video" / f"{vid}.mp4"
                audio = SIQ2 / "audio" / "wav" / f"{vid}.wav"
                if not (video.exists() and audio.exists()):
                    n_missing += 1
                    continue
                items.append({
                    "qid": q["qid"], "vid": vid, "split": split, "question": q["q"].strip(),
                    "answers": [q[f"a{i}"].strip() for i in range(N_OPTIONS)],
                    "correct": int(q["answer_idx"]) + 1,     # qa files are 0-based
                    "video": str(video), "audio": str(audio),
                })
    print(f"{len(items)} questions have video and audio; {n_missing} skipped (media not downloaded)")
    if subset == "one":
        items = items[:1]
    elif subset == "pilot":
        items = items[:PILOT_N]
    return items


def build_conversation(item, cond):
    options = "\n".join(f"{i}. {a}" for i, a in enumerate(item["answers"], 1))
    content = []
    # media first, so questions about the same clip share a cached prefix
    if cond in ("video", "both"):
        content.append({"type": "video_url", "video_url": {"url": f"file://{item['video']}"}})
    if cond in ("audio", "both"):
        content.append({"type": "audio_url", "audio_url": {"url": f"file://{item['audio']}"}})
    text = TASK_TEXT.format(input_sentence=INPUT_SENTENCE[cond], question=item["question"],
                            options=options)
    content.append({"type": "text", "text": text})
    return [{"role": "user", "content": content}], text


def read_scores(out):
    """Log-probability of each option number at the answer position.

    The answer position is the first generated token that isn't just whitespace, so a leading
    newline or space doesn't hide the number.
    """
    gen = out.outputs[0]
    pos = 0
    for i, tok_id in enumerate(gen.token_ids):
        cand = gen.logprobs[i].get(tok_id)
        if cand is not None and (cand.decoded_token or "").strip():
            pos = i
            break
    first = gen.logprobs[pos]   # {token_id: Logprob}
    lp = {}
    for cand in first.values():
        s = (cand.decoded_token or "").strip()
        if s in DIGITS:
            k = int(s)
            lp[k] = max(lp.get(k, -math.inf), cand.logprob)
    top = sorted(first.values(), key=lambda c: -c.logprob)
    return lp, top, pos


def make_row(item, cond, out):
    lp, top, pos = read_scores(out)
    ks = range(1, N_OPTIONS + 1)
    mass = sum(math.exp(v) for v in lp.values())
    probs = {k: (math.exp(lp[k]) / mass if k in lp and mass > 0 else 0.0) for k in ks}
    pred = max(probs, key=probs.get) if mass > 0 else None
    return {
        "qid": item["qid"], "vid": item["vid"], "split": item["split"], "condition": cond,
        "prompt_version": PROMPT_VERSION, "num_frames": NUM_FRAMES,
        "question": item["question"], "answers": item["answers"],
        "correct": item["correct"], "pred": pred, "is_correct": int(pred == item["correct"]),
        **{f"logprob_{k}": (round(lp[k], 5) if k in lp else None) for k in ks},
        **{f"p_{k}": round(probs[k], 5) for k in ks},
        "digit_mass": round(mass, 5),            # share of first-token probability on 1-4
        "top_token": (top[0].decoded_token if top else None),
        "answer_pos": pos,                       # 0 = first token; >0 = whitespace came first
        "n_prompt_tokens": len(out.prompt_token_ids),
    }, top


def summarize(path):
    rows = [json.loads(l) for l in open(path)]
    rows = [r for r in rows if r.get("status", "ok") == "ok"]
    print(f"\n=== Summary of {path.name} ({len(rows)} scored question-conditions) ===")
    print(f"{'condition':<8} {'n':>5} {'accuracy':>9} {'mean p(correct)':>16} {'digit mass':>11}")
    by = {}
    for r in rows:
        by.setdefault(r["condition"], []).append(r)
    for c in CONDITIONS:
        rs = by.get(c, [])
        if not rs:
            continue
        acc = sum(r["is_correct"] for r in rs) / len(rs)
        pc = sum(r[f"p_{r['correct']}"] for r in rs) / len(rs)
        dm = sum(r["digit_mass"] for r in rs) / len(rs)
        print(f"{c:<8} {len(rs):>5} {acc:>9.1%} {pc:>16.3f} {dm:>11.3f}")
    pred = {(r["qid"], r["condition"]): r["pred"] for r in rows}
    ids = {r["qid"] for r in rows}
    for a, b in [("video", "both"), ("blind", "audio")]:
        pairs = [(pred[(i, a)], pred[(i, b)]) for i in ids if (i, a) in pred and (i, b) in pred]
        if pairs:
            changed = sum(x != y for x, y in pairs) / len(pairs)
            print(f"Answer changed {a} -> {b} (adding audio): {changed:.0%} of {len(pairs)} questions")
    print("Chance accuracy is 25% (4 options).")


def check_stage(path, subset):
    """Automatic sanity checks between stages. Returns a list of problems (empty = fine)."""
    rows = [json.loads(l) for l in open(path)]
    ok = [r for r in rows if r.get("status", "ok") == "ok"]
    problems = []
    errors = len(rows) - len(ok)
    if not ok:
        return ["no successfully scored rows"]
    if errors / len(rows) > 0.05:
        problems.append(f"{errors} of {len(rows)} rows are errors (more than 5%)")
    mass = sum(r["digit_mass"] for r in ok) / len(ok)
    if mass < 0.8:
        problems.append(f"mean digit mass {mass:.2f} < 0.8: Qwen is not answering with a number")
    # media must actually reach the model: one-minute clips should add many tokens
    toks = {}
    for r in ok:
        toks.setdefault(r["condition"], []).append(r["n_prompt_tokens"])
    mean = {c: sum(v) / len(v) for c, v in toks.items()}
    if "blind" in mean:
        for c, extra in [("video", 500), ("audio", 200), ("both", 700)]:
            if c in mean and mean[c] < mean["blind"] + extra:
                problems.append(f"{c} prompts average {mean[c]:.0f} tokens vs blind {mean['blind']:.0f}: "
                                f"the {c} input may not be loading")
    print(f"\nChecks after '{subset}': mean prompt tokens "
          + ", ".join(f"{c} {m:.0f}" for c, m in mean.items())
          + f"; mean digit mass {mass:.3f}; errors {errors}")
    return problems


def run_subset(llm, params, subset, conditions, t0):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS / f"{TAG}_siq2_scores_{subset}.jsonl"
    done = set()
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            if r.get("status", "ok") == "ok":
                done.add((r["qid"], r["condition"]))
    items = load_items(subset)
    tasks = [(it, c) for it in items for c in conditions if (it["qid"], c) not in done]
    # same clip and condition next to each other, so prefix caching reuses the encoded media
    tasks.sort(key=lambda t: (t[0]["vid"], CONDITIONS.index(t[1]), t[0]["qid"]))
    print(f"\n######## subset '{subset}': {len(items)} questions, {len(tasks)} to score "
          f"(already done: {len(done)}) -> {out_path}")

    with open(out_path, "a") as f:
        for start in range(0, len(tasks), BATCH):
            batch = tasks[start:start + BATCH]
            convs = [build_conversation(it, c) for it, c in batch]
            try:
                outs = llm.chat([cv for cv, _ in convs], params, use_tqdm=False,
                                chat_template_kwargs=CHAT_KW)
            except Exception as e:   # one bad file shouldn't sink the batch: retry one by one
                print(f"  batch failed ({type(e).__name__}: {e}); retrying items one at a time")
                outs = []
                for cv, _ in convs:
                    try:
                        outs.append(llm.chat([cv], params, use_tqdm=False,
                                             chat_template_kwargs=CHAT_KW)[0])
                    except Exception as e2:
                        outs.append(e2)
            for (it, c), (_, text), out in zip(batch, convs, outs):
                if isinstance(out, Exception):
                    f.write(json.dumps({"qid": it["qid"], "condition": c,
                                        "status": f"error: {str(out)[:300]}"}) + "\n")
                    continue
                row, top = make_row(it, c, out)
                f.write(json.dumps(row) + "\n")
                if subset == "one":
                    print(f"\n----- {c} | prompt tokens: {row['n_prompt_tokens']} -----")
                    print(text)
                    print("Top first tokens: " + ", ".join(
                        f"{t.decoded_token!r} {math.exp(t.logprob):.3f}" for t in top[:8]))
                    print(f"pred {row['pred']}  correct {row['correct']}  "
                          f"digit mass {row['digit_mass']:.3f}  answer position {row['answer_pos']}  "
                          f"generated {out.outputs[0].text!r}")
            f.flush()
            print(f"  {min(start + BATCH, len(tasks))}/{len(tasks)} scored "
                  f"({(time.time() - t0) / 60:.1f} min elapsed)", flush=True)
    if out_path.exists():
        summarize(out_path)
    return out_path


def main():
    global NUM_FRAMES, TAG, CHAT_KW, MODEL_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", choices=["one", "pilot", "all", "staged"], default="staged",
                    help="staged = one, then pilot, then all, in one job, stopping if a check fails; "
                         "pilot = one, then pilot")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--tp", type=int, default=4, help="number of GPUs (tensor parallel size)")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--num-frames", type=int, default=NUM_FRAMES)
    ap.add_argument("--model", default=MODEL_DIR, help="model folder (default: Qwen3-Omni)")
    ap.add_argument("--tag", default=TAG, help="name used in the results file")
    ap.add_argument("--no-thinking", action="store_true", help="turn off reasoning (Nemotron etc.)")
    args = ap.parse_args()
    NUM_FRAMES, TAG, MODEL_DIR = args.num_frames, args.tag, os.path.expanduser(args.model)
    CHAT_KW = {"enable_thinking": False} if args.no_thinking else None
    print(f"model {MODEL_DIR} | tag {TAG} | thinking {'off' if CHAT_KW else 'default'} | {NUM_FRAMES} frames")
    conditions = [c for c in args.conditions.split(",") if c]
    stages = {"staged": ["one", "pilot", "all"], "pilot": ["one", "pilot"]}.get(args.subset, [args.subset])

    from vllm import LLM, SamplingParams   # imported here so --help works without a GPU
    t0 = time.time()
    llm = LLM(model=MODEL_DIR, tensor_parallel_size=args.tp, trust_remote_code=True,
              max_model_len=args.max_model_len, gpu_memory_utilization=0.90, seed=0,
              allowed_local_media_path=MEDIA_ROOT,
              limit_mm_per_prompt={"video": 1, "audio": 1},
              media_io_kwargs={"video": {"num_frames": NUM_FRAMES}})
    print(f"Model loaded in {(time.time() - t0) / 60:.1f} min", flush=True)
    # up to 4 tokens so a leading newline/space can be skipped; we only read the answer position
    params = SamplingParams(max_tokens=4, temperature=0.0, logprobs=TOP_LOGPROBS)

    for stage in stages:
        path = run_subset(llm, params, stage, conditions, t0)
        if stage != "all":
            problems = check_stage(path, stage)
            if problems:
                print("\nSTOPPING before the next stage. Problems found:")
                for p in problems:
                    print("  - " + p)
                raise SystemExit(2)
            print("Checks passed.")
    print(f"\nAll stages finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
