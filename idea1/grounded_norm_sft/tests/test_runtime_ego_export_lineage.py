"""CPU guards for the exact baseline-export to Ego transfer lineage."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from grounded_norm_sft.runtime.errors import ExportError
from grounded_norm_sft.runtime.runner import _verify_export_lineage

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / 'provenance/psc_b1_export_49664312/runs/b1_train/export_b1_seed17_e3_5f4efe0f2e83e59f_u00261_epoch/export_report.json'
PARENT = 'facddd4dec4e608bd4b81ff11a7fbcc754a914b58a224ffa411a5aee7c599456'
TRANSFER = '69149611760b02d3e3b9cb857b6d0711b0d17fd78e22ad3829e970147b0e400f'
PINS = 'ce23477b896b681c421c8edb5a3addfc524e8558d00942c51d7326e2d32c039a'


@pytest.fixture
def lineage():
    launch = {'phase': 'ego_eval', 'arm': 'B1', 'seed': 17,
              'seal_a': {'path': str(ROOT / 'provenance/SEAL_A_EGO_TRANSFER_ADDENDUM_20261023.txt'),
                         'sha256': TRANSFER},
              'ego': {'adapter_parent_seal_a': {
                  'path': str(ROOT / 'provenance/SEAL_A_BASELINE_PROTOCOL_20261022.txt'), 'sha256': PARENT}}}
    return SimpleNamespace(phase='ego_eval', launch=launch, pins_sha256=PINS), json.loads(REPORT.read_text())


def test_known_real_export_and_both_seals(lineage):
    ctx, report = lineage
    result = _verify_export_lineage(ctx, report, REPORT)
    assert result['kind'] == 'ego_transfer'
    assert result['parent_seal_a_sha256'] == PARENT
    assert report['identity']['seed'] == 17 and report['identity']['epochs'] == 3
    assert report['checkpoint'].endswith('/u00261_epoch')


@pytest.mark.parametrize('change', ['pins', 'report_pins', 'parent', 'phase', 'arm', 'transfer', 'missing_parent'])
def test_reject_wrong_identity(lineage, change):
    ctx, report = lineage
    if change == 'pins': ctx.pins_sha256 = '0' * 64
    if change == 'report_pins': report['provenance']['pins_sha256'] = '0' * 64
    if change == 'parent': ctx.launch['ego']['adapter_parent_seal_a']['sha256'] = '0' * 64
    if change == 'phase': ctx.phase = 'b1_eval'
    if change == 'arm': ctx.launch['arm'] = 'B0'
    if change == 'transfer': ctx.launch['seal_a']['sha256'] = '0' * 64
    if change == 'missing_parent': ctx.launch['ego'].clear()
    with pytest.raises(ExportError): _verify_export_lineage(ctx, report, REPORT)


@pytest.mark.parametrize('which', ['parent', 'addendum'])
@pytest.mark.parametrize('missing', [False, True])
def test_reject_missing_or_tampered_seal_bytes(lineage, tmp_path, which, missing):
    ctx, report = lineage
    ref = ctx.launch['seal_a'] if which == 'addendum' else ctx.launch['ego']['adapter_parent_seal_a']
    bad = tmp_path / 'seal.txt'
    if not missing: bad.write_bytes(Path(ref['path']).read_bytes() + b'\n')
    ref['path'] = str(bad)
    with pytest.raises(ExportError): _verify_export_lineage(ctx, report, REPORT)


def test_reject_changed_checkpoint_report(lineage, tmp_path):
    ctx, report = lineage
    report['checkpoint'] = report['checkpoint'].replace('u00261_epoch', 'u00174_epoch')
    bad = tmp_path / 'export_report.json'
    bad.write_text(json.dumps(report))
    with pytest.raises(ExportError, match='audited checkpoint'): _verify_export_lineage(ctx, report, bad)


def test_same_seal_preserved_and_still_checks_pins(lineage):
    ctx, report = lineage
    ctx.phase = 'b1_eval'
    ctx.launch['seal_a']['sha256'] = PARENT
    assert _verify_export_lineage(ctx, report, REPORT)['kind'] == 'same_seal'
    ctx.pins_sha256 = '0' * 64
    with pytest.raises(ExportError, match='pins'): _verify_export_lineage(ctx, report, REPORT)
