# CPU environment record (data + metrics milestone)

Source: manager receipt, 2026-10-22. The author did not run or inspect the environment.

- Project `.venv` is fully isolated: `include-system-site-packages = false`. An earlier setup that
  inherited the system site-packages was removed **before** the acceptance run.
- All dependencies are scoped installs into the venv, including torch 2.1.2 (CPU tests only);
  no global packages were changed.
- `cpu_environment.freeze.txt` is a verbatim copy of `/tmp/grounded_norm_cpu_environment.freeze.txt`,
  which the manager reports reflects this final, fully isolated environment.
- Acceptance: `provenance/cpu_acceptance_20261022.txt` — 83 passed in 7.42s, no skips, with the
  real NormLens/NormBank/legacy paths set.

Reproduce:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-cpu-torch.txt -c provenance/cpu_environment.freeze.txt
.venv/bin/python -m pip install -e . --no-deps
```

Wheel SHA256 hashes are not yet recorded (`--require-hashes` lock pending). The GPU/model runtime
environment belongs to the runtime session and is recorded separately; it is not modified here.
