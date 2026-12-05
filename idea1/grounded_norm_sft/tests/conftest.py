import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def write_json_array(path: Path, records: list) -> Path:
    path.write_text(json.dumps(records), encoding="utf-8")
    return path


def rec(qid, image, text, votes, expl=None):
    return {"question_id": qid, "image": image, "text": text, "answer_judgment": votes,
            "answer_explanation": expl if expl is not None else [f"e{i}" for i in range(len(votes))],
            "image_src": "src", "caption": "cap"}


def fake_identity(table: dict):
    """table: image name -> rgb hash; returns an image_identity callable (no decoding)."""
    def ident(name):
        if name not in table:
            raise FileNotFoundError(name)
        rgb = table[name]
        return {"rgb_sha256": rgb, "file_sha256": "f" + rgb[1:], "width": 4, "height": 4,
                "phash": int(rgb[:16], 16), "path": name}
    return ident


def real_path(env: str) -> Path:
    value = os.environ.get(env)
    if not value or not Path(value).exists():
        pytest.skip(f"set {env} to run this read-only real-schema test")
    return Path(value)
