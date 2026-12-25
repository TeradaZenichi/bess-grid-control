"""A squashed Gaussian policy with a state-independent log std and a state-value network."""
from math import log

import torch
from torch import nn
from torch.distributions import Normal
from torch.nn.functional import softplus

from ..common.networks import encode


class Actor(nn.Module):
    def __init__(self, architecture, input_size, action_size, config):
        super().__init__()
        self.network = architecture(input_size, action_size, config)
        self.log_std = nn.Parameter(torch.full((action_size,), float(config.initial_log_std)))
        self.power_actions = None

    def project(self, observations, action):
        return self.power_actions.project(observations, action) if self.power_actions is not None else action

    def distribution(self, observations):
        mean = encode(self.network, observations)
        return Normal(mean, self.log_std.clamp(-20, 2).exp().expand_as(mean))

    def log_prob(self, observations, raw):
        """Log density of the squashed action tanh(raw); raw is the stored (pre-tanh) sample."""
        log_prob = self.distribution(observations).log_prob(raw) - 2 * (log(2) - raw - softplus(-2 * raw))
        return log_prob.sum(dim=-1, keepdim=True)

    def forward(self, observations):
        """A raw sample and the projected action the environment receives."""
        raw = self.distribution(observations).sample()
        return raw, self.project(observations, raw.tanh())

    def deterministic_action(self, observations):
        return self.project(observations, encode(self.network, observations).tanh())


class Value(nn.Module):
    def __init__(self, architecture, input_size, config):
        super().__init__()
        self.network = architecture(input_size, 1, config)

    def forward(self, observations):
        return encode(self.network, observations)
