"""Night variants of the direct agents. They extend controllers/, which they do not change."""
from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn

from controllers.common.demand import node_load
from controllers.common.networks import Critic, encode
from controllers.common.observation import FEATURE_NAMES
from controllers.common.radial import radial, single
from controllers import sac
from controllers.common.radial_collection import ResidualCollector
from controllers.common.torch_collection import TorchCollector
from .analytic import Analytic, GridStep, ev_table  # noqa: F401 (found by name in run.py)


def structured(actions, soc, b, dt):
    """Phase kW and kvar of six actions: net power inside the SoC limits, then the radial correction around it."""
    high = ((b.max_soc - soc) * b.capacity / dt / b.eta_charge).clamp_min(0).minimum(b.charge_limit)
    low = ((soc - b.min_soc) * b.capacity / dt * b.eta_discharge).clamp_min(0).minimum(b.discharge_limit)
    net = actions[:, :1].to(soc.dtype)
    return radial(actions[:, 1:], (net * torch.where(net > 0, high, low))[:, 0], soc, b, dt)


class StructuredCollector(TorchCollector):
    """Action 0 sets the net power inside the SoC limits; actions 1 to 5 are the radial correction around it."""

    def __init__(self, trainer, count, scopes, training=False):
        super().__init__(trainer, count, scopes, training)
        self.battery = single(self.env.bess, self.target)

    def dispatch(self, lanes, actions, before):
        env = self.env
        command = structured(actions, before.bess_soc[lanes, self.target, None], self.battery, env.dt)
        dispatch = env.zero_bess.clone()
        dispatch[lanes[:, None], self.target, self.phases] = command / env.base_kva
        return dispatch


class Structured:
    """Six actions as net power plus zero-sum transfer plus Q, starting at the idle battery."""

    COLLECTOR = StructuredCollector

    def prepare(self):
        sizes = super().prepare()
        last = [*self.actor.network.modules()][-1]
        nn.init.uniform_(last.weight[:6], -1e-3, 1e-3)
        nn.init.zeros_(last.bias[:6])
        if hasattr(self, "target_actor"):
            self.target_actor.load_state_dict(self.actor.state_dict())
        return sizes


class TwoCritic(Critic):
    """Values of the bill (with gamma) and of the grid penalties of the step (gamma 0)."""

    def __init__(self, architecture, input_size, action_size, config):
        super().__init__(architecture, input_size, action_size, config)
        self.value[-1] = nn.Linear(self.value[-1].in_features, 2)


class Decomposed:
    """Reward in two parts, bill and grid, each with its own value and discount."""

    REWARD_SIZE = 2

    def reward(self, collector, rewards, before, after, ended):
        weights = {k: v for k, v in self.objective().items() if k in ("voltage", "unbalance", "branch_overload")}
        grid = sum(v * collector.terms[k] for k, v in weights.items()) * self.case.dt_h * self.REWARD_SCALE
        total = super().reward(collector, rewards, before, after, ended)
        self.replay_rewards = torch.stack((total - grid, grid), dim=1)
        return total

    def update(self, batch):
        config, state, following = self.config, batch["state"], batch["next_state"]
        sac = hasattr(self, "log_alpha")
        discount = torch.cat((batch["discount"], 0 * batch["discount"]), dim=1)
        with torch.no_grad():
            if sac:
                action, log_prob = self.actor(following)
            else:
                action = self.target_actor(following, config.target_noise, config.noise_clip)
            q1, q2 = self.target.q1(following, action), self.target.q2(following, action)
            q = torch.where(q1[:, :1] < q2[:, :1], q1, q2)
            if sac:
                q = q - torch.cat((self.alpha * log_prob, 0 * log_prob), dim=1)
            backup = batch["reward"] + discount * q
        critic_loss = sum((c(state, batch["action"]) - backup).square().sum(1).mean() for c in (self.critic.q1, self.critic.q2))
        self.optimizer.critic.zero_grad(), critic_loss.backward(), self.optimizer.critic.step()
        self.critic_updates = getattr(self, "critic_updates", 0) + 1
        losses = {"critic_loss": critic_loss.detach()}
        self.critic.requires_grad_(False)
        ema = get_ema_multi_avg_fn(decay=1 - config.tau)
        if sac:
            action, log_prob = self.actor(state)
            q = torch.minimum(self.critic.q1(state, action).sum(1, True), self.critic.q2(state, action).sum(1, True))
            actor_loss = (self.alpha.detach() * log_prob - q).mean()
            self.optimizer.actor.zero_grad(), actor_loss.backward(), self.optimizer.actor.step()
            alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
            self.optimizer.alpha.zero_grad(), alpha_loss.backward(), self.optimizer.alpha.step()
            losses |= {"actor_loss": actor_loss.detach(), "alpha_loss": alpha_loss.detach(), "alpha": self.alpha.detach()}
        else:
            if self.critic_updates % config.policy_delay == 0:
                z = encode(self.actor.network, state)
                actor_loss = -self.critic.q1(state, z.tanh()).sum(1).mean()
                actor_loss += config.logit_penalty * (z.abs() - 2).relu().square().mean()
                self.optimizer.actor.zero_grad(), actor_loss.backward(), self.optimizer.actor.step()
                self.actor_loss = actor_loss.detach()
            losses["actor_loss"] = self.actor_loss
        self.critic.requires_grad_(True)
        with torch.no_grad():
            ema(list(self.target.parameters()), list(self.critic.parameters()), 0)
            if not sac and self.critic_updates % config.policy_delay == 0:
                ema(list(self.target_actor.parameters()), list(self.actor.parameters()), 0)
        return losses


class NormCritic(Critic):
    """Critic with layer normalization after every hidden layer (BRO, SimBa, CrossQ family)."""

    def __init__(self, architecture, input_size, action_size, config):
        super().__init__(architecture, input_size, action_size, config)
        for name in ("encoder", "value"):
            layers = []
            for layer in getattr(self, name):
                layers += [nn.LayerNorm(size), layer] if isinstance(layer, nn.ReLU) else [layer]
                size = getattr(layer, "out_features", None)
            setattr(self, name, nn.Sequential(*layers))


class ValueAnalytic(Structured):
    """Exact gradient of the step (bill, wear and grid) plus a learned value of the next state.

    A replayed state is played again with the current actor: the simulator gives cost and next SoC, both with
    gradients, and the network V gives the value of the stored energy. No action value is learned."""

    ACTION_MODE, REWARD_SCALE = "per_phase", 1 / 25  # also for the economic objective alone
    REWARD_SIZE = 2  # time and SoC of the state
    LOSSES = ("critic_loss", "actor_loss")

    def architecture(self, input_size, action_size):
        super().architecture(input_size, action_size)
        self.critic = nn.Module()
        self.critic.v = self.config.network(input_size, 1, self.config)
        self.target = deepcopy(self.critic).requires_grad_(False)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr)
        return self.actor, self.critic

    def prepare(self):
        sizes = super().prepare()
        self.step_model = None
        self.column = FEATURE_NAMES.index("soc_frac") - self.config.history_steps - len(FEATURE_NAMES)
        return sizes

    def model(self):
        if self.step_model is None:
            c, o = self.collector, self.objectives
            self.step_model = GridStep(c.env, c.target, c.meter, c.columns, o.buses, self.objective(),
                                       (o.v_min, o.v_max, o.vuf_max), ev_table(self.case))
            self.battery = c.battery
            self.idle = torch.as_tensor(node_load(self.case, self.bess))
        return self.step_model

    def reward(self, collector, rewards, before, after, ended):
        self.replay_rewards = torch.stack((before.index.double(), before.bess_soc[:, collector.target]), dim=1)
        return super().reward(collector, rewards, before, after, ended)

    def play(self, batch, actor):
        """Reward and next state of the actor on the replayed states."""
        model, b, dt = self.model(), self.battery, self.case.dt_h
        index, soc = batch["reward"].double().split(1, dim=1)
        index = index[:, 0].long()
        command = structured(actor.deterministic_action(batch["state"]), soc, b, dt)
        point = b.operate(soc, command[:, None, :, 0], command[:, None, :, 1], dt)
        terms, power = model.terms(index, torch.stack((point.active_kw, point.reactive_kvar), dim=-1)[:, 0], meter=True)
        weights, buy, sell = self.objective(), *model.env.prices[index, :2].unbind(1)
        bill = lambda p: p * torch.where(p > 0, buy, sell) * dt
        net = point.active_kw[:, 0].sum(1)
        throughput = (b.eta_charge * net.relu() + (-net).relu() / b.eta_discharge + point.inverter_loss_kw[:, 0]) * dt
        cost = sum(weights[name] * value for name, value in terms.items() if name in weights)
        cost = cost + bill(power) - bill(self.idle[index]) + weights["throughput"] * throughput
        cost = cost + weights["soc_reserve"] * dt * (point.soc[:, 0] - self.objectives.degradation["calendar_soc"]).relu()
        gain = self.energy_value * (self.config.gamma * point.soc[:, 0] - soc[:, 0]) - cost
        following = batch["next_state"].clone()
        following[:, self.column] = point.soc[:, 0].float()
        return (gain[:, None] * self.REWARD_SCALE).float(), following

    def update(self, batch):
        reward, following = self.play(batch, self.actor)
        self.target.requires_grad_(False)
        value = reward + batch["discount"] * self.target.v(following)
        critic_loss = (self.critic.v(batch["state"]) - value.detach()).square().mean()
        self.critic_optimizer.zero_grad(), critic_loss.backward(), self.critic_optimizer.step()
        actor_loss = -value.mean()
        self.optimizer.actor.zero_grad(), actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.)
        self.optimizer.actor.step()
        with torch.no_grad():
            get_ema_multi_avg_fn(decay=1 - self.config.tau)(list(self.target.parameters()), list(self.critic.parameters()), 0)
        return {"critic_loss": critic_loss.detach(), "actor_loss": actor_loss.detach()}


RESTART = 1 / 96  # per lane and step


class Restart:
    """Draws a new SoC in each training lane about once a day. An empty battery cannot pay the losses of any action, so
    lanes that stay empty for weeks fill the replay with states where nothing matters."""

    def prepare(self):
        self.column = FEATURE_NAMES.index("soc_frac") - self.config.history_steps - len(FEATURE_NAMES)
        return super().prepare()

    def sample(self, states, total):
        collector, chosen = self.collector, [lane for lane in states if torch.rand(()) < RESTART]
        if chosen:
            observation = collector.env.observe()
            soc = observation.bess_soc.clone()
            for lane, value in Restart.draw(self, chosen).items():
                soc[lane, collector.target] = value
                collector.history[lane, -1, FEATURE_NAMES.index("soc_frac")] = value
                states[lane] = states[lane].clone()
                states[lane][self.column] = value
            collector.env._observation = replace(observation, bess_soc=soc)
        return super().sample(states, total)

    def draw(self, lanes):
        low, high = self.bess["soc_min_frac"], self.bess["soc_max_frac"]
        return {lane: low + float(torch.rand(())) * (high - low) for lane in lanes}


class WaterValue:
    """Pays the stored energy at the mean buy price in full (as the water value of hydro reservoirs), whatever gamma:
    the step reward then already carries the use of the battery later, and gamma can be small or zero."""

    def reward(self, collector, rewards, before, after, ended):
        rewards = super().reward(collector, rewards, before, after, ended)
        kept = (1 - self.config.gamma) * after.bess_soc[:, collector.target]
        return rewards + self.energy_value * kept * getattr(self, "REWARD_SCALE", 1.)


class LearnedBaseCollector(ResidualCollector):
    """The base power comes from a trained economic agent instead of the MPC."""

    def __init__(self, trainer, count, scopes, training=False):
        super().__init__(trainer, count, scopes, training)
        self.teacher, steps = trainer.teacher, trainer.teacher.config.history_steps
        self.past = torch.zeros((count, steps, len(FEATURE_NAMES)))
        self.seen = torch.zeros((count, steps), dtype=torch.bool)

    def encode(self, obs, selected, *, clear=False, loads=None):
        self.clearing = clear
        super().encode(obs, selected, clear=clear, loads=loads)

    def update_forecast(self, obs, selected, loads):
        TorchCollector.update_forecast(self, obs, selected, loads)
        sample = TorchCollector.features(self, obs)
        keep = ~(selected & self.clearing)
        past = torch.cat((self.past[:, 1:] * keep[:, None, None], sample[:, None]), dim=1)
        seen = torch.nn.functional.pad(self.seen[:, 1:] & keep[:, None], (0, 1), value=True)
        self.past = torch.where(selected[:, None, None], past, self.past)
        self.seen = torch.where(selected[:, None], seen, self.seen)
        with torch.no_grad():
            state = torch.cat((self.past[selected].flatten(1), self.seen[selected]), dim=1)
            power = self.teacher.actor.deterministic_action(state)[:, 0].double() * self.teacher.actions.rating
        bess = self.trainer_bess
        floor = (obs.bess_soc[selected, self.target] - bess["soc_min_frac"]) * bess["e_cap_kwh"] - self.margin
        self.base[selected] = power.maximum(-floor.clamp_min(0) * bess["eta_discharge"] / self.env.dt)


class LearnedBase:
    """Residual on the economic SAC of 2026-12-25 (seed 41, 9078 CHF); keeps the loss margin of the MPC base."""

    COLLECTOR = LearnedBaseCollector
    TEACHER = "results/economic_20261225/sac_idle_s41/actor.pt"

    def prepare(self):
        sizes = super().prepare()
        checkpoint = torch.load(self.TEACHER, map_location="cpu", weights_only=False)
        self.teacher = sac.trainer(checkpoint["settings"])
        self.teacher.prepare()
        self.teacher.actor.load_state_dict(checkpoint["actor"])
        LearnedBaseCollector.trainer_bess, LearnedBaseCollector.margin = self.bess, self.mpc.margin
        return sizes
