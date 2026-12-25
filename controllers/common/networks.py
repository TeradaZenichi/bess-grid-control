import torch
from torch import nn


def encode(network, observations):
    return network(**observations) if isinstance(observations, dict) else network(observations)


class Critic(nn.Module):
    def __init__(self, architecture, input_size, action_size, config):
        super().__init__()
        hidden = config.hidden_sizes[-1] if architecture.flatten else config.hidden_size
        self.encoder = architecture(input_size, hidden, config)
        self.value = nn.Sequential(nn.Linear(hidden + action_size, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, observations, actions):
        state = encode(self.encoder, observations)
        return self.value(torch.cat((state, actions), dim=-1))
