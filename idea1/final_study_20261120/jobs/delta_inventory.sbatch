#!/bin/bash
#SBATCH --job-name=norms-gpu-check
#SBATCH --account=bjyy-delta-gpu
#SBATCH --partition=gpuA100x8-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=60G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=/scratch/bjuv/ssingh40/mml_final_20261120/final_study_20261120/audit/gpu-check-%j.log
set -euo pipefail
cd /scratch/bjuv/ssingh40/mml_final_20261120
nvidia-smi
runtime/bin/python - <<'PY'
import json, torch, transformers
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 1
p = torch.cuda.get_device_properties(0)
x = torch.randn((1024,1024), device='cuda', dtype=torch.bfloat16, requires_grad=True)
y = (x @ x).float().square().mean()
y.backward()
torch.cuda.synchronize()
assert torch.isfinite(y) and torch.isfinite(x.grad).all()
print(json.dumps({'status':'inventory_and_bf16_backward_passed','gpu':p.name,'vram_bytes':p.total_memory,'torch':torch.__version__,'cuda':torch.version.cuda,'transformers':transformers.__version__,'note':'Technical inventory only; no model training or scientific result.'}))
PY
