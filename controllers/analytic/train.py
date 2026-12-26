"""One differentiable step and a learned continuation value."""
from copy import deepcopy

import torch
from torch.optim.swa_utils import get_ema_multi_avg_fn

from ..common.analytic import AnalyticTrainer
from ..common.direct import Unbalance
from ..common.networks import encode
from ..common.observation import FEATURE_NAMES
from ..common.structured import structured


class ValueAnalytic(Unbalance, AnalyticTrainer):
    ACTION_MODE = "structured"
    REWARD_SIZE = 2  # step and SoC
    LOSSES = ("critic_loss", "actor_loss")

    def architecture(self, input_size, action_size):
        super().architecture(input_size, action_size)
        self.critic = self.config.network(input_size, 1, self.config).to(self.device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr)

    def reward(self, collector, rewards, before, after, ended):
        self.replay_rewards = torch.stack((before.index.double(), before.bess_soc[:, collector.target]), dim=1)
        return super().reward(collector, rewards, before, after, ended)

    def play(self, batch, actor):
        """Reward and next state of the actor on the replayed states."""
        model, b, dt = self.model(), self.collector.battery, self.case.dt_h
        index, soc = batch["reward"].double().split(1, dim=1)
        index = index[:, 0].long()
        command = structured(actor.deterministic_action(batch["state"]), soc, b, dt, self.collector.margin)
        point = b.operate(soc, command[:, None, :, 0], command[:, None, :, 1], dt)
        terms, power = model.terms(index, torch.stack((point.active_kw, point.reactive_kvar), dim=-1)[:, 0], meter=True)
        cost = sum(model.weights[name] * value for name, value in terms.items() if name in model.weights)
        if self.economic:
            buy, sell = model.env.prices[index, :2].unbind(1)
            bill = lambda p: p * torch.where(p > 0, buy, sell) * dt
            net = point.active_kw[:, 0].sum(1)
            throughput = (b.eta_charge * net.relu() + (-net).relu() / b.eta_discharge + point.inverter_loss_kw[:, 0]) * dt
            cost = cost + bill(power) - bill(power - net) + model.weights["throughput"] * throughput
            cost = cost + model.weights["soc_reserve"] * dt * (point.soc[:, 0] - self.objectives.degradation["calendar_soc"]).relu()
            cost = cost - self.energy_value * (self.config.gamma * point.soc[:, 0] - soc[:, 0])
        # Only SoC is replayed for the continuation value, as in the pilot.
        following = deepcopy(batch["next_state"])
        history = following if self.config.flatten else following["history"]
        column = FEATURE_NAMES.index("soc_frac")
        if self.config.flatten:
            history = history[:, :-self.config.history_steps].reshape(len(index), -1, len(FEATURE_NAMES))
        history[:, -1, column] = point.soc[:, 0].float()
        return (-cost[:, None] * self.REWARD_SCALE).float(), following

    def update(self, batch):
        reward, following = self.play(batch, self.actor)
        value = reward + batch["discount"] * encode(self.target, following)
        critic_loss = (encode(self.critic, batch["state"]) - value.detach()).square().mean()
        self.critic_optimizer.zero_grad(), critic_loss.backward(), self.critic_optimizer.step()
        actor_loss = -value.mean()
        self.improve(actor_loss)
        with torch.no_grad():
            get_ema_multi_avg_fn(decay=1 - self.config.tau)(list(self.target.parameters()), list(self.critic.parameters()), 0)
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach()}
