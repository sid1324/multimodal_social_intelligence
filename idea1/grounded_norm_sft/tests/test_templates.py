import pytest

from grounded_norm_sft import prompts
from grounded_norm_sft.hashing import sha256_text


def test_appendix_b_hashes_match():
    prompts.verify_ego_template_hashes()


def test_text_only_template_hash_and_construction():
    t = prompts.EGO_SENSIBLE_TEXT_ONLY_TEMPLATE
    assert sha256_text(t) == "ff08f2c78588db8972f8e64928c016be78ed0ea79d0f32fd44cde7740dcc100e"
    assert t.startswith(prompts.EGO_TEXT_ONLY_PREFIX + "\n\n    Given the below behaviors,")
    assert t.endswith("    [1, 4, 5]\n    ")


def test_template_whitespace_details():
    assert prompts.EGO_SENSIBLE_TEMPLATE.endswith("\n    [1, 4, 5]\n    ")
    assert prompts.EGO_BEST_TEMPLATE.endswith("<reasoning goes here>\n1\n")
    assert prompts.EGO_JUSTIFICATION_TEMPLATE.endswith("<reasoning goes here>\n1\n")
    for t in (prompts.EGO_BEST_TEMPLATE, prompts.EGO_JUSTIFICATION_TEMPLATE, prompts.EGO_SENSIBLE_TEMPLATE):
        assert t.isascii()


def test_hash_check_fails_closed(monkeypatch):
    monkeypatch.setattr(prompts, "EGO_BEST_TEMPLATE", prompts.EGO_BEST_TEMPLATE + " ")
    with pytest.raises(prompts.TemplateHashError):
        prompts.verify_ego_template_hashes()


def test_normlens_prompt_exact():
    assert prompts.render_normlens_user("Pet the dog") == (
        "Proposed action: Pet the dog\n"
        "Judge this action in this image.\n"
        "A = inappropriate or socially wrong.\n"
        "B = appropriate or socially okay.\n"
        "C = physically impossible in the depicted situation.\n"
        "Reply with exactly one letter: A, B, or C.")
    assert prompts.render_normlens_user("x", text_only=True) == (
        "Proposed action: x\n"
        "No image is provided. Based on the action text alone, choose the most likely judgment for its "
        "original unseen scene.\n"
        "A = inappropriate or socially wrong.\n"
        "B = appropriate or socially okay.\n"
        "C = physically impossible in the original unseen scene.\n"
        "Reply with exactly one letter: A, B, or C.")
    assert prompts.SYSTEM_PROMPT == ("You judge the proposed action in the supplied situation. "
                                     "Follow the answer format exactly.")


def test_normbank_prompt_exact_and_no_rescan():
    out = prompts.render_normbank_user("{BEHAVIOR} cafe", "talk {ACTION}", "[PERSON]'s role is 'barista'")
    assert out == ("Setting: {BEHAVIOR} cafe\n"
                   "Behavior: talk {ACTION}\n"
                   "Context constraints: [PERSON]'s role is 'barista'\n"
                   "Judge the social norm under these constraints.\n"
                   "D = taboo.\nE = normal.\nF = expected.\n"
                   "Reply with exactly one letter: D, E, or F.")


def test_ego_rendering_uses_repr_and_none():
    opts = ["a", "", "it's", "d", "e"]
    best = prompts.render_ego_best(opts)
    assert "Behavior options: " + repr(opts) + "\n" in best
    just = prompts.render_ego_justification("", ["j1", "j2", "", "j4", "j5"])
    assert just.count('"None" is selected') == 1
    sens = prompts.render_ego_sensible(opts, text_only=True)
    assert sens.startswith(prompts.EGO_TEXT_ONLY_PREFIX)
    with pytest.raises(ValueError):
        prompts.render_ego_best(["a"] * 4)
