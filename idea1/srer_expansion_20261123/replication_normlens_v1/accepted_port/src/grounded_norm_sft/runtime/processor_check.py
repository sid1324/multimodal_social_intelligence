"""Processor-only verification (CPU, no model weights): plan 6.2/A3 boundary checks with the
actual processor on one permitted training image.

Checks: image exists (before anything loads), processor assets (no weights/code), exact chat
template of the pinned revision, special-token IDs vs the pinned config, the A3 pixel budget
(set, read back, and exercised with synthetic tiny/huge images whose merged visual-token counts
must land in [64, 256]), and through the existing Serializer: closed nonthinking prefix, image
run bracketing, action-span alignment, <=1024 tokens, single-token A/B/C (image and text-only
prompts) and D/E/F (synthetic NormBank text, not dataset content).
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from ..constants import VISUAL_TOKENS_MAX, VISUAL_TOKENS_MIN
from .errors import MissingImageError, PinError
from .pins import verify_transformers

SYNTHETIC_ACTION = "Wave hello to the person nearby."
SYNTHETIC_NORMBANK = ("a public library", "talking loudly on the phone", "other people are reading quietly")
BUDGET_PROBES = {"tiny_32x32": (32, 32), "square_512x512": (512, 512), "huge_4000x3000": (4000, 3000),
                 "wide_3000x400": (3000, 400)}


def verify_processor(processor_dir: str, image_path: str, action: str, example_id: str, pins: Mapping,
                     allow_unpinned_transformers: bool = False) -> dict:
    image_path = Path(image_path)
    if not image_path.is_file():
        raise MissingImageError(f"verification image not found: {image_path}")
    from .model import excluded_answer_ids, load_processor, prepare_process_env, validate_serialized

    prepare_process_env()
    report: dict = {"pinned_transformers": True}
    try:
        report["transformers"] = verify_transformers(pins)
    except PinError as exc:
        if not allow_unpinned_transformers:
            raise
        report["pinned_transformers"] = False
        report["transformers_pin_failure"] = str(exc)
    from PIL import Image

    from ..data.images import decode_rgb
    from ..serializer import QuarantineError, Serializer

    processor, report["processor"] = load_processor(processor_dir, pins, require_pin=False)
    excluded = excluded_answer_ids(report["processor"]["tokens"])
    ser = Serializer(processor)
    img = decode_rgb(image_path)
    s_img = ser.normlens(example_id, action, img, text_only=False)
    validate_serialized(s_img, "normlens", excluded)
    s_txt = ser.normlens(example_id, action, None, text_only=True)
    validate_serialized(s_txt, "normlens_text_only", excluded, s_img.answer_token_ids)
    s_nb = ser.normbank("synthetic-normbank-probe", *SYNTHETIC_NORMBANK)
    validate_serialized(s_nb, "normbank", excluded)
    report["normlens_image"] = {**s_img.metadata(), "image_size": list(img.size)}
    report["normlens_text_only"] = s_txt.metadata()
    report["normbank_synthetic"] = s_nb.metadata()
    if set(s_img.answer_token_ids) & set(s_nb.answer_token_ids):
        raise PinError("A/B/C and D/E/F answer token IDs overlap")
    probes = {}
    for name, (w, h) in BUDGET_PROBES.items():
        try:
            sp = ser.normlens(f"budget-probe-{name}", SYNTHETIC_ACTION, Image.new("RGB", (w, h), (127, 127, 127)),
                              text_only=False)
            probes[name] = {"visual_tokens": sp.num_visual_tokens, "ok": True}
        except QuarantineError as exc:
            probes[name] = {"ok": False, "error": str(exc)}
    report["budget_probes"] = probes
    report["visual_token_range"] = [VISUAL_TOKENS_MIN, VISUAL_TOKENS_MAX]
    report["passed"] = all(p["ok"] for p in probes.values())
    report["note"] = ("processor-only check; no model weights loaded"
                      + ("" if report["pinned_transformers"] else "; NOT a pinned verification (transformers pin failed)"))
    return report
