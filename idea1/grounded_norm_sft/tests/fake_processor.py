"""Minimal Qwen-like fake processor for CPU serializer tests (not the real tokenizer).

Tokens: registered special markers | words | single other characters. Offsets are exact.
Images are dicts {"grid": (t, h, w)}; merged visual tokens = t*h*w // merge_size**2.
"""

import re

SPECIALS = ["<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|vision_start|>", "<|vision_end|>",
            "<think>", "</think>"]
_PATTERN = re.compile("|".join(re.escape(s) for s in SPECIALS) + r"|\w+|[^\w]", re.UNICODE)


class FakeTokenizer:
    def __init__(self):
        self.vocab = {s: i for i, s in enumerate(SPECIALS)}
        self.inv = dict(enumerate(SPECIALS))

    def _id(self, tok):
        if tok not in self.vocab:
            self.vocab[tok] = len(self.vocab)
            self.inv[self.vocab[tok]] = tok
        return self.vocab[tok]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        matches = list(_PATTERN.finditer(text))
        out = {"input_ids": [self._id(m.group(0)) for m in matches]}
        if return_offsets_mapping:
            out["offset_mapping"] = [(m.start(), m.end()) for m in matches]
        return out

    def convert_tokens_to_ids(self, tok):
        return self.vocab.get(tok)

    def decode(self, ids):
        return "".join(self.inv[i] for i in ids)


class _ImageProcessor:
    merge_size = 2


class FakeProcessor:
    image_token = "<|image_pad|>"

    def __init__(self, system_default=False):
        self.tokenizer = FakeTokenizer()
        self.image_processor = _ImageProcessor()
        self.system_default = system_default

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        out = ""
        if self.system_default and messages[0]["role"] != "system":
            out += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        for m in messages:
            content = m["content"]
            if isinstance(content, list):
                content = "".join("<|vision_start|><|image_pad|><|vision_end|>" if c["type"] == "image" else c["text"]
                                  for c in content)
            out += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
        return out + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __call__(self, text, images=None, return_tensors=None):
        (s,) = text
        grids = []
        if images:
            assert s.count(self.image_token) == len(images)
            pieces = s.split(self.image_token)
            s = pieces[0]
            for img, nxt in zip(images, pieces[1:]):
                t, h, w = img["grid"]
                grids.append([t, h, w])
                s += self.image_token * (t * h * w // 4) + nxt
        out = {"input_ids": [self.tokenizer(s)["input_ids"]]}
        if grids:
            out["image_grid_thw"] = grids
        return out
