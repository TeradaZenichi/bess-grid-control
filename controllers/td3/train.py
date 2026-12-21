"""TD3 training: the SAC trainer with a deterministic actor, target smoothing and delayed actor updates."""
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

from . import Config
from .networks import Actor
from ..sac.actions import ActivePowerActions
from ..sac.networks import Critic, encode
from ..sac.train import SACTrainer


class TD3Trainer(SACTrainer):
    """Collection, replay, validation and objective hooks of SACTrainer; specialists put their SAC objective first
    (class NodeCostTD3(NodeCostSAC, TD3Trainer)), so their hooks wrap this update."""

    LOSSES = ("critic_loss", "actor_loss")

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
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_actor.reflect_noise = False
        self.optimizer = SimpleNamespace(
            actor=torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr),
            critic=torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr),
        )
        self.critic_updates, self.actor_loss = 0, torch.zeros((), device=self.device)
        return self.actor, self.critic

    def explore(self, states):
        """The actor plus Gaussian exploration noise in the latent action."""
        return self.actor(states, self.config.exploration_noise)

    def hpo(self, trial):
        self.config.actor_lr = trial.suggest_float("actor_lr", 1e-4, 1e-3, log=True)
        return super().hpo(trial)

    def update(self, batch):
        config = self.config
        # Bellman target with a smoothed target action
        with torch.no_grad():
            next_action = self.target_actor(batch["next_state"], config.target_noise, config.noise_clip)
            next_q = torch.minimum(self.target.q1(batch["next_state"], next_action),
                                   self.target.q2(batch["next_state"], next_action))
            backup = batch["reward"] + batch["discount"] * next_q

        # Critic update
        q1 = self.critic.q1(batch["state"], batch["action"])
        q2 = self.critic.q2(batch["state"], batch["action"])
        critic_loss = (q1 - backup).square().mean() + (q2 - backup).square().mean()
        self.optimizer.critic.zero_grad()
        critic_loss.backward()
        self.optimizer.critic.step()
        self.critic_updates += 1

        # Delayed actor update and target moves
        if self.critic_updates % config.policy_delay == 0:
            self.critic.requires_grad_(False)
            z = encode(self.actor.network, batch["state"])
            action = self.actor.project(batch["state"], z.tanh())
            actor_loss = -self.critic.q1(batch["state"], action).mean()
            if getattr(config, "logit_penalty", 0):
                actor_loss += config.logit_penalty * (z.abs() - 2).relu().square().mean()
            self.optimizer.actor.zero_grad()
            actor_loss.backward()
            self.optimizer.actor.step()
            self.critic.requires_grad_(True)
            self.actor_loss = actor_loss.detach()
            update_ema = get_ema_multi_avg_fn(decay=1 - config.tau)
            with torch.no_grad():
                update_ema(list(self.target.parameters()), list(self.critic.parameters()), 0)
                update_ema(list(self.target_actor.parameters()), list(self.actor.parameters()), 0)

        return {"critic_loss": critic_loss.detach(), "actor_loss": self.actor_loss}
