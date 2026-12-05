"""Focused frozen flag eligibility and deterministic selection checks."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('taxonomy', Path(__file__).parents[1] / 'scripts/report_dev_taxonomy.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def test_tied_modal_is_ambiguous_but_has_no_correctness_or_error_label():
    f = m.flags({'gold': None, 'pred': 2}, {'vote_probs': [.5, .5, 0]})
    assert f == dict(feasibility_crossing=False, contextual_swap=False, ambiguous=True, modal_tie=True, correct=None)

def test_impossible_is_feasibility_error_not_contextual_swap():
    assert m.flags({'gold': 0, 'pred': 2}, {'vote_probs': [1, 0, 0]})['feasibility_crossing']
    assert not m.flags({'gold': 0, 'pred': 2}, {'vote_probs': [1, 0, 0]})['contextual_swap']
    assert m.flags({'gold': 2, 'pred': 1}, {'vote_probs': [0, 0, 1]})['feasibility_crossing']
    assert m.flags({'gold': 0, 'pred': 1}, {'vote_probs': [.75, .25, 0]})['contextual_swap']

def test_native_missing_predictions_fail_and_calibrated_mass_unavailable():
    import pytest
    from grounded_norm_sft.metrics.normlens import ScoringError
    labels = {'a': dict(vote_probs=[1, 0, 0], unique_mode=0, action='act', image='x.jpg', normalized_entropy=0, agreement_stratum='HA')}
    row = dict(example_id='a', condition='image', seed=None, cond_logprobs=[-1.0986122886681098]*3)
    with pytest.raises(ScoringError):
        m.analyze([row], labels, ['a', 'b'], True)
    report = m.analyze([row], labels, ['a'], True)
    assert report['categories']['format_failure'] == dict(count=None, denominator=0)
    assert report['summary']['valid_mass'] is None
    assert report['rows'][0]['format_failure'] is None

def test_selection_is_immutable_id_order_not_input_or_confidence_order():
    rows = [dict(example_id=x, keep=x!='a') for x in ['e', 'd', 'a', 'c', 'b']]
    assert m.select(rows, lambda r: r['keep']) == ['b', 'c', 'd']
