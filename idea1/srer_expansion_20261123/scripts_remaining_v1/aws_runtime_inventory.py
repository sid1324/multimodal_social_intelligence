"""Read-only runtime checks plus disposable BF16 backward; no model/training.

Run using the relocated pinned environment, never the system Python. The exact
historical Python/Pillow decoder check fails closed after interpreter relocation.
"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    if args.output.exists():
        raise ValueError('Do not overwrite an inventory attempt')
    report = {'status': 'started', 'scientific_trained_artifact': False,
              'hardware_tier': 'aws_l40s_feasibility', 'script_sha256': sha(__file__),
              'python': sys.version, 'python_executable': sys.executable,
              'platform': platform.platform()}
    try:
        if sys.flags.optimize:
            raise ValueError('Python optimization would disable original assertions')
        port = Path(os.environ['SRER_PORT_ROOT']).resolve()
        if port == (ROOT/'runtime_port').resolve():
            raise ValueError('Use a fresh isolated SRER_PORT_ROOT')
        expected = json.loads((ROOT/'audit/runtime_port_preparation.json').read_text())['all_source_sha256']
        actual = {str(p.relative_to(port)): sha(p) for p in (port/'src').rglob('*.py')}
        if actual != expected:
            raise ValueError('Scientific runtime source differs from preparation')
        report['source_sha256'] = actual
        sys.path.insert(0, str(port/'src'))
        from grounded_norm_sft.runtime.model import prepare_process_env
        prepare_process_env()
        from grounded_norm_sft.runtime.pins import load_pins, verify_runtime_packages
        from input_acceptance import verify_decoder
        pins, pin_sha = load_pins()
        report['prior_port_pins_sha256'] = pin_sha
        verify_runtime_packages(pins)
        report['decoder'] = verify_decoder(ROOT/'audit/input_historical_decoder.json')
        import torch
        import transformers
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError('Exactly one visible CUDA GPU is required')
        p = torch.cuda.get_device_properties(0)
        if 'L40S' not in p.name or p.total_memory < 44*1024**3:
            raise ValueError('Prospective tier requires L40S with >=44 GiB VRAM')
        report.update(gpu=p.name, vram_bytes=p.total_memory,
                      capability=list(torch.cuda.get_device_capability(0)),
                      driver=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version',
                          '--format=csv,noheader'], text=True).strip(),
                      torch=torch.__version__, cuda=torch.version.cuda,
                      transformers=transformers.__version__)
        report['packages'] = {k: importlib.metadata.version(k) for k in
                              ('torch','peft','accelerate','safetensors','transformers','Pillow')}
        env = sorted(f'{d.metadata["Name"]}=={d.version}' for d in importlib.metadata.distributions())
        report['environment_sha256'] = hashlib.sha256('\n'.join(env).encode()).hexdigest()
        report['modeling_sha256'] = sha(Path(transformers.__file__).parent/'models/qwen3_5/modeling_qwen3_5.py')
        x = torch.randn((1024,1024), device='cuda', dtype=torch.bfloat16, requires_grad=True)
        y = (x @ x).float().square().mean()
        y.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(y) or not torch.isfinite(x.grad).all():
            raise ValueError('BF16 backward produced nonfinite values')
        report.update(status='inventory_and_bf16_backward_passed', runtime_and_decoder_verified=True,
                      note='Technical inventory only; native acceptance, full input audit and matched full-update/memory profile remain required.')
    except Exception as exc:
        report.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as handle:
            handle.write(json.dumps(report, sort_keys=True)+'\n')
        print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
