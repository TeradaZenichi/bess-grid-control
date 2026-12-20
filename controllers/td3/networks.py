"""A deterministic tanh actor; TD3 uses the twin critics of controllers.sac.networks."""
import torch
from torch import nn

from ..sac.networks import encode


class Actor(nn.Module):
    def __init__(self, architecture, input_size, action_size, config):
        super().__init__()
        self.network = architecture(input_size, action_size, config)
        self.power_actions = None

    def project(self, observations, action):
        return self.power_actions.project(observations, action) if self.power_actions is not None else action

    def forward(self, observations, noise=0.0, clip=1.0):
        """Latent action in [-1, 1] plus clipped Gaussian noise, then the power projection the critics see."""
        latent = encode(self.network, observations).tanh()
        if noise:
            latent = (latent + (noise * torch.randn_like(latent)).clamp(-clip, clip)).clamp(-1, 1)
        return self.project(observations, latent)

    def deterministic_action(self, observations):
        return self(observations)
