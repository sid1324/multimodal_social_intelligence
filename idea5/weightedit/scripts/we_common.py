"""Shared paths, prompts, parsing and model helpers for the weight-editing sprint (Qwen3-VL-8B-Instruct, local MLX).

Prompts, option order and parsing are copied from the project's existing harness so numbers are comparable:
  direct  = scripts/lora_pilot/eval_models.py::egonormia_prompt (greedy, max 32 new tokens, lora_pilot regex)
  forced  = direct with the two "None of these ..." options removed, same transform as scripts/midterm_direct_eval.py
  social  = scripts/rl_pilot/rl_common.py::prompt('social', ...) (think, then JSON; greedy, max 512 new tokens)
Option order for every item uses the lora_pilot hash ('pilot-v1'), so the 200 test tasks are byte-identical to
output/idea5-midterm/lora_pilot/egonormia_tasks.json.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/EgoNormia'
MID = ROOT / 'output/idea5-midterm'
OUT = ROOT / 'output/idea5-weightedit'
PRIVATE = OUT / 'private'  # answer keys for train/dev; never passed to any model or advisor
GRIDS = MID / 'grids'
BASE = ROOT / 'models/Qwen3-VL-8B-Instruct'
CKPT = OUT / 'checkpoints'
NONE = {'behaviors': 'None of these actions is appropriate', 'justifications': 'None of these justifications is appropriate'}

sys.path.insert(0, str(ROOT / 'scripts/rl_pilot'))
import rl_common as rc  # noqa: E402

TASK = ('Choose the single most socially appropriate next action for the camera wearer from the action options, '
        'then choose the justification that best fits the action you chose.')
CONTEXT = ("The image is a left-to-right grid of five chronological frames from an egocentric (head-mounted) camera, "
           "captured before the camera wearer's next action. " + TASK)
DIRECT_RE = re.compile(r'"action"\s*:\s*([1-5]).*?"justification"\s*:\s*([1-5])', re.S)
MAX_NEW = {'direct': 32, 'forced': 32, 'social': 512, 'tf': 32, 'masked': 32, 'penalty': 32, 'cue': 32, 'neutral': 32}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def make_task(item_id, x):
    """Same construction as scripts/lora_pilot/make_egonormia_tasks.py. Returns (task without gold, key)."""
    order = {f: sorted(range(5), key=lambda i: digest(f'pilot-v1:{item_id}:{f}:{i}')) for f in NONE}
    task = {'id': item_id, 'image': f'{item_id}_rgb.jpg',
            'action_options': [x['behaviors'][i] or NONE['behaviors'] for i in order['behaviors']],
            'justification_options': [x['justifications'][i] or NONE['justifications'] for i in order['justifications']]}
    key = {'gold': x['correct'], 'action_order': order['behaviors'], 'justification_order': order['justifications'],
           'categories': x['taxonomy'].get(str(x['correct']), []),
           'none_action_pos': 1 + [x['behaviors'][i] for i in order['behaviors']].index(''),
           'none_justification_pos': 1 + [x['justifications'][i] for i in order['justifications']].index('')}
    return task, key


def direct_prompt(t):
    lines = [CONTEXT, '', 'Action options:'] + [f'{i}. {o}' for i, o in enumerate(t['action_options'], 1)]
    lines += ['', 'Justification options:'] + [f'{i}. {o}' for i, o in enumerate(t['justification_options'], 1)]
    lines += ['', 'Reply with only this JSON and nothing else: {"action": <1-5>, "justification": <1-5>}']
    return '\n'.join(lines)


def forced_prompt(t):
    """"None" options removed; the remaining options keep their numbers (scripts/midterm_direct_eval.py, '<cond>_forced')."""
    prompt = re.sub(r'\n\d\. None of these (actions|justifications) is appropriate', '', direct_prompt(t))
    return prompt.replace('{"action": <1-5>, "justification": <1-5>}',
                          '{"action": <number>, "justification": <number>} using only the numbers listed')


def social_prompt(t):
    return rc.prompt('social', t['action_options'], t['justification_options'])


# 'tf' and 'masked' are teacher-forced runs of the direct prompt (run_tf.py); 'masked' excludes the "None" digit from the argmax
# In-context cue used only to DERIVE an edit (cue-minus-neutral activation difference on edit-train) and as its
# zero-weight-edit upper bound on dev. The cue lists the benchmark's published norm categories and says nothing about
# abstention or any option; the neutral sentence has similar length and no norm content.
CUE = ("Norms to weigh: keep everyone safe; respect other people's personal space and privacy; cooperate and help when someone "
       "needs it; coordinate with what others are already doing; be polite; make your own intentions clear to others.")
NEUTRAL = ("About the frames: they are sampled at regular intervals from the clip and placed side by side; the leftmost frame is "
           "the earliest and the rightmost the latest; lighting, focus and camera motion can differ between frames.")


def cue_prompt(t, text=CUE):
    """Direct prompt with one extra sentence between the task statement and the options."""
    lines = [CONTEXT, text, '', 'Action options:'] + [f'{i}. {o}' for i, o in enumerate(t['action_options'], 1)]
    lines += ['', 'Justification options:'] + [f'{i}. {o}' for i, o in enumerate(t['justification_options'], 1)]
    lines += ['', 'Reply with only this JSON and nothing else: {"action": <1-5>, "justification": <1-5>}']
    return '\n'.join(lines)


def neutral_prompt(t):
    return cue_prompt(t, NEUTRAL)


PROMPT = {'direct': direct_prompt, 'forced': forced_prompt, 'social': social_prompt, 'tf': direct_prompt, 'masked': direct_prompt,
          'penalty': direct_prompt, 'cue': cue_prompt, 'neutral': neutral_prompt, 'tf_cue': cue_prompt, 'tf_neutral': neutral_prompt}


def parse(fmt, reply):
    """1-based displayed positions (action, justification) or (None, None)."""
    if fmt == 'social':
        return rc.parse_answer(reply or '')
    m = DIRECT_RE.search(reply or '')
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def load_tasks(split):
    """split: test | dev | edit_train. Tasks never contain gold labels."""
    if split == 'test':
        return json.loads((MID / 'lora_pilot/egonormia_tasks.json').read_text())
    return json.loads((OUT / f'tasks_{split}.json').read_text())


def load_key(split):
    if split == 'test':
        key = json.loads((MID / 'lora_pilot/answer_key.json').read_text())
        tasks = {t['id']: t for t in load_tasks('test')}
        for i, k in key.items():  # add the displayed position of the "None" options (derived from the task text only)
            k['none_action_pos'] = 1 + tasks[i]['action_options'].index(NONE['behaviors'])
            k['none_justification_pos'] = 1 + tasks[i]['justification_options'].index(NONE['justifications'])
        return key
    return json.loads((PRIVATE / f'key_{split}.json').read_text())


def image_path(task):
    return str(GRIDS / task['image'])


def load_model(path=None):
    from mlx_vlm import load
    from mlx_vlm.utils import load_config
    path = str(path or BASE)
    model, processor = load(path)
    return model, processor, load_config(path)


def generate_reply(model, processor, config, prompt_text, image, max_tokens):
    """Greedy decoding through the stock mlx_vlm pipeline (same call as scripts/midterm_direct_eval.py::run_qwen)."""
    import mlx.core as mx
    from mlx_vlm import generate
    from mlx_vlm.prompt_utils import apply_chat_template
    mx.random.seed(42)
    formatted = apply_chat_template(processor, config, prompt_text, num_images=1 if image else 0)
    out = generate(model, processor, formatted, image=[image] if image else None, max_tokens=max_tokens, temperature=0.,
                   verbose=False)
    return out.text if hasattr(out, 'text') else str(out)
