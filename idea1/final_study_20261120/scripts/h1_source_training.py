"""Clean H1 optimization core; no loading, submission, or historical-code edits.

The caller supplies the pinned native forward and immutable input mappings.
Production GPU acceptance and launch sealing are still required.
"""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'multimodal_social_intelligence/grounded_norm_sft/src'))
from grounded_norm_sft.objective import vote_ce
from grounded_norm_sft.runtime.train import build_optimizer, _finite


class H1Trainer:
    def __init__(self, named_params, forward, schedule, inputs, targets):
        self.named_params = sorted(named_params, key=lambda pair: pair[0])
        self.params = [p for _, p in self.named_params]
        if not self.params or not all(p.requires_grad for p in self.params):
            raise ValueError('Nonempty trainable parameter list required')
        self.forward = forward
        self.schedule = deepcopy(schedule)
        self.inputs, self.targets = inputs, deepcopy(targets)
        if schedule['arm'] not in ('normbank_only', 'normlens_only', 'videonorms_only'):
            raise ValueError('Only isolated source-only controls are supported')
        if (schedule['learning_rate'] != 1e-4 or
                schedule['lr_policy'] != 'constant_from_first_step_no_warmup' or
                schedule['gradient_clip'] != 1 or schedule['optimizer_reset_at_source_boundary']):
            raise ValueError('Schedule changes the locked optimizer contract')
        if schedule['steps'] != len(schedule['units']):
            raise ValueError('Incorrect step count')
        for unit in schedule['units']:
            task = unit['task']
            if task != schedule['arm'].removesuffix('_only'):
                raise ValueError('Unknown source')
            if not 1 <= len(unit['ids']) <= 16 or len(set(unit['ids'])) != len(unit['ids']):
                raise ValueError('Invalid source minibatch')
            if unit['loss_denominator'] != 16 or unit['source_weight'] != 1:
                raise ValueError('Unmatched partial-batch normalization or source weights')
            if any(i not in inputs[task] or i not in targets[task] for i in unit['ids']):
                raise ValueError('Schedule references missing training input/target')
        self.optimizer = build_optimizer(self.params)
        self.next_update = 0
        self.failed = False

    def save_checkpoint(self, path, *, input_digest):
        """Save only at a completed update; caller binds all input/runtime assets."""
        if self.failed:
            raise ValueError('Cannot checkpoint a failed update')
        if not isinstance(input_digest, str) or len(input_digest) != 64:
            raise ValueError('A SHA256 input/runtime contract digest is required')
        state = {
            'version': 1, 'input_digest': input_digest,
            'schedule_digest': hashlib.sha256(json.dumps(
                self.schedule, sort_keys=True).encode()).hexdigest(),
            'next_update': self.next_update,
            'parameters': {n: p.detach().cpu().clone() for n, p in self.named_params},
            'optimizer': self.optimizer.state_dict(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + '.tmp')
        try:
            with tmp.open('wb') as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def load_checkpoint(self, path, *, input_digest):
        """Restore trusted local checkpoint, rejecting altered schedules/assets."""
        if self.next_update != 0:
            raise ValueError('Resume requires a fresh trainer')
        state = torch.load(path, map_location='cpu', weights_only=True)
        schedule_digest = hashlib.sha256(json.dumps(
            self.schedule, sort_keys=True).encode()).hexdigest()
        if (state['version'] != 1 or state['input_digest'] != input_digest or
                state['schedule_digest'] != schedule_digest):
            raise ValueError('Checkpoint contract mismatch')
        if not 0 <= state['next_update'] <= self.schedule['steps']:
            raise ValueError('Checkpoint update outside schedule')
        saved = state['parameters']
        if set(saved) != {n for n, _ in self.named_params}:
            raise ValueError('Checkpoint parameter names differ')
        for name, p in self.named_params:
            if saved[name].shape != p.shape or saved[name].dtype != p.dtype:
                raise ValueError(f'Checkpoint shape/dtype differs: {name}')
            _finite(saved[name], name)
        expected_cuda_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if len(state['cuda_rng']) != expected_cuda_count:
            raise ValueError('Checkpoint CUDA RNG topology differs')
        with torch.no_grad():
            for name, p in self.named_params:
                p.copy_(saved[name])
        self.optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        if state['cuda_rng']:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        self.next_update = state['next_update']

    def backward_unit(self, unit):
        losses = []
        task = unit['task']
        for key in unit['ids']:
            logits, answer_ids = self.forward(task, self.inputs[task][key])
            loss = vote_ce(logits, answer_ids, self.targets[task][key])
            (loss / 16).backward()
            losses.append(float(loss.detach()))
        return sum(losses) / 16

    def run_update(self, index):
        if self.failed:
            raise ValueError('Failed trainer must be discarded')
        if index != self.next_update or not 0 <= index < self.schedule['steps']:
            raise ValueError('Updates must run once in schedule order')
        if any(g['lr'] != 1e-4 for g in self.optimizer.param_groups):
            raise ValueError('Learning rate changed')
        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss = self.backward_unit(self.schedule['units'][index])
            for name, p in self.named_params:
                if p.grad is None:
                    raise ValueError(f'Trainable parameter has no gradient: {name}')
                _finite(p.grad, f'gradient {name}')
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0, error_if_nonfinite=True)
            self.optimizer.step()
            for name, p in self.named_params:
                _finite(p, f'updated parameter {name}')
        except Exception:
            self.failed = True
            self.optimizer.zero_grad(set_to_none=True)
            raise  # Caller must stop; no retry after a possibly partial optimizer step.
        self.next_update += 1
        return {'update': index, 'source': self.schedule['units'][index]['task'],
                'weighted_loss': loss, 'gradient_norm_before_clip': float(norm), 'lr': 1e-4}
