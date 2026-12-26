"""Deterministic policies trained through the simulated grid."""
import torch
from torch import nn

from .grid_step import GridStep, ev_table
from .networks import encode
from .radial import radial
from .training import Trainer


class Actor(nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def project(self, states, action):
        return action

    def deterministic_action(self, states):
        return encode(self.network, states).tanh()


class AnalyticTrainer(Trainer):
    def architecture(self, input_size, action_size):
        self.actor = Actor(self.config.network(input_size, action_size, self.config)).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr)
        self.critic = None
        self.step_model = None

    def explore(self, states):
        action = self.actor.deterministic_action(states)
        return (action + self.config.exploration_noise * torch.randn_like(action)).clamp(-1, 1)

    def model(self):
        if self.step_model is None:
            c, o = self.collector, self.objectives
            self.step_model = GridStep(c.env, c.target, c.meter, c.columns, o.buses, self.objective(),
                                       (o.v_min, o.v_max, o.vuf_max), ev_table(self.case))
        return self.step_model

    def improve(self, loss):
        self.actor_optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.)
        self.actor_optimizer.step()


class Analytic:
    """One-step correction of the recorded base, without a critic."""

    REWARD_SIZE = 3
    LOSSES = ("actor_loss",)

    def prepare(self):
        sizes = super().prepare()
        self.loss_price = getattr(self, "energy_price", 0.) + self.objective().get("throughput", 0.)
        return sizes

    def hpo(self, trial):
        c = self.config
        c.actor_lr = trial.suggest_float("actor_lr", 1e-4, 3e-3, log=True)
        vars(c).update(c.network.hpo(trial))
        self.optuna_trial = trial
        return self.train(trial=f"{trial.study.study_name}_trial_{trial.number:03d}")["score"]

    def reward(self, collector, rewards, before, after, ended):
        self.replay_rewards = torch.stack((before.index.double(), self.base_before, before.bess_soc[:, collector.target]), dim=1)
        return super().reward(collector, rewards, before, after, ended)

    def sample(self, states, total):
        self.base_before = self.collector.base.clone()  # the collector moves to the next base before the reward is stored
        return super().sample(states, total)

    def update(self, batch):
        model = self.model()
        index, base, soc = batch["reward"].double().split(1, dim=1)
        index = index[:, 0].long()
        action = self.actor.deterministic_action(batch["state"])
        command = radial(action, base[:, 0], soc, self.collector.battery, model.env.dt)
        point = self.collector.battery.operate(soc, command[:, None, :, 0], command[:, None, :, 1], model.env.dt)
        command = torch.stack((point.active_kw, point.reactive_kvar), dim=-1)[:, 0]
        cost = model.cost(index, command) + self.loss_price * point.inverter_loss_kw[:, 0] * model.env.dt
        loss = cost.mean() * self.REWARD_SCALE
        self.improve(loss)
        return {"actor_loss": loss.detach()}
