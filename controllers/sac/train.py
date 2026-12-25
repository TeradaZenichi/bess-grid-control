"""SAC networks, exploration and gradient updates."""
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

from . import Config
from .networks import Actor
from ..common.actions import ActivePowerActions
from ..common.networks import Critic
from ..common.training import Trainer


class SACTrainer(Trainer):
    LOSSES = ("critic_loss", "actor_loss", "alpha_loss", "alpha")  # means per episode in training.jsonl

    def __init__(self, config=None):
        super().__init__(config if config is not None else Config())

    def architecture(self, input_size, action_size):
        self.actor = Actor(self.config.network, input_size, action_size, self.config)
        if isinstance(getattr(self, "actions", None), ActivePowerActions):
            self.actor.power_actions = self.actions
        self.critic = nn.Module()
        self.critic.q1 = Critic(self.config.network, input_size, action_size, self.config)
        self.critic.q2 = Critic(self.config.network, input_size, action_size, self.config)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.log_alpha = nn.Parameter(torch.tensor(self.config.alpha, dtype=torch.float32, device=self.device).log())
        self.target_entropy = -float(action_size)
        self.optimizer = SimpleNamespace(
            actor=torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr),
            critic=torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr),
            alpha=torch.optim.Adam([self.log_alpha], lr=self.config.alpha_lr),
        )
        return self.actor, self.critic

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def explore(self, states):
        """Exploratory actions of the actor after warmup: stochastic samples."""
        return self.actor(states)[0]

    def update(self, batch):
        # Bellman target
        with torch.no_grad():
            next_action, next_log_prob = self.actor(batch["next_state"])
            next_q = torch.minimum(self.target.q1(batch["next_state"], next_action),
                                   self.target.q2(batch["next_state"], next_action))
            backup = batch["reward"] + batch["discount"] * (next_q - self.alpha * next_log_prob)

        # Critic update
        q1 = self.critic.q1(batch["state"], batch["action"])
        q2 = self.critic.q2(batch["state"], batch["action"])
        critic_loss = (q1 - backup).square().mean() + (q2 - backup).square().mean()
        self.optimizer.critic.zero_grad()
        critic_loss.backward()
        self.optimizer.critic.step()

        # Actor update
        self.critic.requires_grad_(False)
        action, log_prob = self.actor(batch["state"])
        q = torch.minimum(self.critic.q1(batch["state"], action), self.critic.q2(batch["state"], action))
        actor_loss = (self.alpha.detach() * log_prob - q).mean()
        self.optimizer.actor.zero_grad()
        actor_loss.backward()
        self.optimizer.actor.step()
        self.critic.requires_grad_(True)

        # Entropy temperature
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.optimizer.alpha.zero_grad()
        alpha_loss.backward()
        self.optimizer.alpha.step()

        # Move each target critic towards its online counterpart.
        update_ema = get_ema_multi_avg_fn(decay=1 - self.config.tau)
        with torch.no_grad():
            update_ema(list(self.target.parameters()), list(self.critic.parameters()), 0)

        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach(),
                "alpha_loss": alpha_loss.detach(), "alpha": self.log_alpha.detach().exp()}

if __name__ == "__main__":
    from . import trainer
    trainer().train()
