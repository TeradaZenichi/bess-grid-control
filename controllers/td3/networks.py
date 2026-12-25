"""A deterministic tanh actor; TD3 uses the twin critics of controllers.common.networks."""
import torch
from torch import nn

from ..common.networks import encode


class Actor(nn.Module):
    def __init__(self, architecture, input_size, action_size, config):
        super().__init__()
        self.network = architecture(input_size, action_size, config)
        if getattr(config, "small_init", False):
            last = self.network[-1] if architecture.flatten else self.network.output
            nn.init.uniform_(last.weight, -1e-3, 1e-3)
            nn.init.zeros_(last.bias)
        self.reflect_noise = getattr(config, "reflect_noise", False)
        self.power_actions = None

    def project(self, observations, action):
        return self.power_actions.project(observations, action) if self.power_actions is not None else action

    def bound(self, noisy):
        clipped = noisy.clamp(-1, 1)
        return 2 * clipped - noisy if self.reflect_noise else clipped

    def forward(self, observations, noise=0.0, clip=1.0):
        """Latent action in [-1, 1] plus clipped Gaussian noise, then the power projection the critics see."""
        latent = encode(self.network, observations).tanh()
        if noise:
            noisy = latent + (noise * torch.randn_like(latent)).clamp(-clip, clip)
            latent = self.bound(noisy)
        return self.project(observations, latent)

    def deterministic_action(self, observations):
        return self(observations)
