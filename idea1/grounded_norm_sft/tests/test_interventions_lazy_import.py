"""Metadata commands must not initialize the tensor runtime."""
import os
from pathlib import Path
import subprocess
import sys

import pytest


def fresh_python(code):
    env = os.environ.copy()
    src = str(Path(__file__).resolve().parents[1] / 'src')
    env['PYTHONPATH'] = os.pathsep.join([src, env.get('PYTHONPATH', '')])
    result = subprocess.run([sys.executable, '-c', code], env=env,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr


def test_launch_import_does_not_import_torch():
    fresh_python("""
import sys
import grounded_norm_sft.interventions.launch
assert 'torch' not in sys.modules
""")


def test_launch_module_help_does_not_import_torch():
    fresh_python("""
import runpy
import sys
sys.argv = ['grounded_norm_sft.interventions.launch', '--help']
try:
    runpy.run_module('grounded_norm_sft.interventions.launch', run_name='__main__')
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError('help did not exit')
assert 'torch' not in sys.modules
""")


@pytest.mark.parametrize('name', ['delta_endpoint', 'full_attention_endpoint', 'interpolate'])
def test_public_endpoint_loads_on_demand(name):
    fresh_python(f"""
import sys
import grounded_norm_sft.interventions as interventions
assert interventions.__all__ == ['delta_endpoint', 'full_attention_endpoint', 'interpolate']
assert 'torch' not in sys.modules
endpoint = getattr(interventions, {name!r})
assert 'torch' in sys.modules
from grounded_norm_sft.interventions import endpoints
assert endpoint is getattr(endpoints, {name!r})
assert getattr(interventions, {name!r}) is endpoint
if {name!r} == 'interpolate':
    clean = object()
    assert endpoint(clean, None, None, eta=0) is clean
""")


def test_unknown_attribute_does_not_import_torch():
    fresh_python("""
import sys
import grounded_norm_sft.interventions as interventions
assert not hasattr(interventions, 'unknown_endpoint')
assert 'torch' not in sys.modules
""")
