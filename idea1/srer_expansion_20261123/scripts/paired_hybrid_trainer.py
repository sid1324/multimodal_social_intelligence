"""Isolated exploratory auxiliary; original SRER implementation stays unchanged."""
import json
import hashlib
from pathlib import Path

import torch
from grounded_norm_sft.interventions.trainer import HybridTrainer
from paired_grounding_objective import paired_grounding_loss


class PairedHybridTrainer(HybridTrainer):
    def __init__(self, *args, pair_protocol_path, pair_protocol_sha256, **kwargs):
        raw = Path(pair_protocol_path).read_bytes()
        if hashlib.sha256(raw).hexdigest() != pair_protocol_sha256:
            raise ValueError('Pair protocol changed')
        protocol = json.loads(raw)
        if protocol['schema'] != 'paired_grounding_training_v1' or protocol['weight'] != .1:
            raise ValueError('Unregistered auxiliary')
        super().__init__(*args, **kwargs)
        self.pair_neighbors = protocol['neighbors']
        self.pair_weight = protocol['weight']
        if len(self.pair_neighbors) != 103 or sum(map(len, self.pair_neighbors.values())) != 148:
            raise ValueError('Incomplete frozen pairs')
        for key, others in self.pair_neighbors.items():
            if key not in self.nl_in or not others or len(set(others)) != len(others):
                raise ValueError('Invalid pair endpoint')
            for other in others:
                if other == key or other not in self.nl_in or key not in self.pair_neighbors[other]:
                    raise ValueError('Invalid symmetric training pair')
        self.identity['paired_grounding'] = dict(protocol_sha256=pair_protocol_sha256,
            objective_sha256=hashlib.sha256(Path(__file__).with_name('paired_grounding_objective.py').read_bytes()).hexdigest(),
            integration_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        self.pair_exposure = []

    def window_loss_terms(self, rows):
        # Complete original clean/perturbed/text gradients first, with every
        # intervention context exited before computing this clean-image term.
        original = super().window_loss_terms(rows)
        self.pair_exposure = []
        for row in rows:
            key = row['normlens_id']
            others = self.pair_neighbors.get(key, [])
            for other in others:
                inputs = (self.nl_in[key], self.nl_in[other])
                with torch.no_grad():
                    logits = []
                    for item in inputs:
                        z, ids = self.forward('normlens', item)
                        logits.append(z[ids].float())
                    loss, score = paired_grounding_loss(*logits, self.nl_q[key], self.nl_q[other])
                    direction = torch.tensor(self.nl_q[key], device=score.device) - torch.tensor(self.nl_q[other], device=score.device)
                    coefficient = -torch.sigmoid(-score) * direction
                    coefficient *= self.pair_weight / (len(rows) * len(others))
                for i, item in enumerate(inputs):
                    z, ids = self.forward('normlens', item)
                    term = ((coefficient if i == 0 else -coefficient).detach() * z[ids].float().log_softmax(-1)).sum()
                    if not torch.isfinite(term):
                        raise ValueError('Nonfinite paired auxiliary')
                    term.backward()
                self.pair_exposure.append(dict(ordinal=row['ordinal'], a=key, b=other,
                    loss=float(loss), coefficient_weight=self.pair_weight/(len(rows)*len(others))))
        return original

    def run_update(self, update):
        result = super().run_update(update)
        result['paired_grounding_exposure'] = list(self.pair_exposure)
        return result
