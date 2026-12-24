"""Rollout storage for labels aligned with the original policy observations."""

from typing import NamedTuple

import numpy as np
import torch as th
from stable_baselines3.common.buffers import RolloutBuffer


class ExpertSamples(NamedTuple):
    observations: th.Tensor
    actions: th.Tensor
    old_values: th.Tensor
    old_log_prob: th.Tensor
    advantages: th.Tensor
    returns: th.Tensor
    expert_actions: th.Tensor


class ExpertRolloutBuffer(RolloutBuffer):
    def reset(self):
        super().reset()
        self.expert_actions = np.full((self.buffer_size, self.n_envs, 2), -1, dtype=np.int64)

    def add(self, *args, expert_actions=None, **kwargs):
        if expert_actions is not None:
            self.expert_actions[self.pos] = expert_actions
        super().add(*args, **kwargs)

    def get(self, batch_size=None):
        if not self.generator_ready:
            self.expert_actions = self.swap_and_flatten(self.expert_actions)
        yield from super().get(batch_size)

    def _get_samples(self, batch_inds, env=None):
        samples = super()._get_samples(batch_inds, env)
        return ExpertSamples(*samples, self.to_torch(self.expert_actions[batch_inds]))


def original_action_loss(policy, observations, labels):
    """Joint categorical cross entropy and per-axis accuracy on valid labels."""
    valid = (labels >= 0).all(dim=1)
    if not valid.any():
        return None, None
    targets = labels[valid].long()
    distribution = policy.get_distribution(observations[valid])
    nll = -distribution.log_prob(targets).mean()
    with th.no_grad():
        accuracy = (distribution.mode() == targets).float().mean().item()
    return nll, accuracy
