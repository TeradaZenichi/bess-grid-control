"""Variants of SAC, TD3 and PPO chosen by config.night (nothing here changes controllers/).

design "direct": the current per-phase agent; "hold": a rule keeps the charge near 50 % and the agent only moves
power between phases (zero sum) and sets Q; "target": as hold, but the agent also chooses the charge level;
"mpc": the residual agent (economic MPC). Options: band (SoC constraint), start_zero, base_only, scale.
"""
from types import SimpleNamespace

import numpy as np
from gymnasium.spaces import Box
import torch

import controllers.base
import controllers.sac.train as sac_train
from controllers import ppo, residual_ppo, residual_sac, residual_td3, sac, td3
from controllers.ppo.train import PPOTrainer
from controllers.residual_sac.cmdp import feasible_score
from controllers.residual_sac.collector import ResidualCollector, radial
from controllers.residual_sac.residual import ResidualSAC
from controllers.sac.train import SACTrainer
from controllers.sac.unbalance import UnbalanceSAC
from controllers.td3.train import TD3Trainer


ALGORITHMS = {"sac": (sac, SACTrainer), "td3": (td3, TD3Trainer), "ppo": (ppo, PPOTrainer)}
RESIDUAL = {"sac": residual_sac, "td3": residual_td3, "ppo": residual_ppo}
RESULTS = controllers.base.ROOT / "results" / "night"
controllers.base.Config.output_path = lambda self, trial, root=None: RESULTS / trial
original_actions = sac_train.bess_actions


def actions(bess, base_kva, config):
    if config.action_mode == "radial" and config.night["design"] == "target":
        space = Box(-1., 1., shape=(6,), seed=config.seed)
        return SimpleNamespace(action_space=space, low=space.low, high=space.high)
    return original_actions(bess, base_kva, config)


sac_train.bess_actions = actions


def hold_power(bess, soc, target):
    """Balanced kW that brings the charge to the target in about one hour (as rules.phase_balance)."""
    return ((target - soc) * bess["e_cap_kwh"]).clip(-bess["p_discharge_max_kw"], bess["p_charge_max_kw"])


class Hold:
    """Stands in for the MPC of the residual collector."""

    def __init__(self, bess):
        self.bess = bess

    def act(self, index, soc, loads):
        return hold_power(self.bess, np.asarray(soc), .5)[:, None, None]


class NightCollector(ResidualCollector):
    def dispatch(self, lanes, actions, before):
        night, env = self.config.night, self.env
        soc = before.bess_soc[lanes, self.target]
        if night["design"] == "target":
            self.base[lanes] = hold_power(self.battery_config, soc, .5 + .35 * actions[:, 5].to(soc.dtype))
        command = radial(night.get("scale", 1.) * actions[:, :5], self.base[lanes], soc[:, None], self.battery, env.dt)
        dispatch = env.zero_bess.clone()
        dispatch[lanes[:, None], self.target, self.phases] = command / env.base_kva
        return dispatch

    def __init__(self, trainer, *args, **kwargs):
        super().__init__(trainer, *args, **kwargs)
        self.battery_config = trainer.bess


class Night:
    """Validate once every config.night["every"] steps and at the end; optional exploration with the base alone."""

    def _validate(self, output, actor, critic, episode, training_steps):
        last = getattr(self, "last_validation", None)
        if last and training_steps - last["training_steps"] < self.config.night["every"] \
                and episode < self.config.num_training_episodes:
            return last
        self.last_validation = super()._validate(output, actor, critic, episode, training_steps)
        score, budget = self.last_validation["score"], self.config.num_training_episodes
        print(f"{output.name} {episode}/{budget} | {training_steps} | {score:.6g}", flush=True)
        return self.last_validation

    def _reuse(self, output, previous, episode, training_steps):
        return previous.result()

    def explore(self, states):
        actions = super().explore(states)
        return actions * (torch.rand_like(actions[:, :1]) >= self.config.night.get("base_only", 0))


class HoldAgent(ResidualSAC):
    """Only the chosen grid terms in the reward: no wear, losses or bill."""

    COLLECTOR = NightCollector

    def prepare(self):
        sizes = super().prepare()
        self.mpc = Hold(self.bess)
        return sizes

    def objective(self):
        return self.objectives.select(self.config.objectives)

    def initial_soc(self, lanes):
        return {lane: .2 + .6 * float(torch.rand(())) for lane in lanes} if self.config.night["design"] == "target" else {}

    def reward(self, collector, rewards, before, after, ended):
        return rewards * self.REWARD_SCALE

    def validation_reward(self, collector, rewards, before, after):
        return rewards


class DirectAgent(UnbalanceSAC):
    def prepare(self):
        sizes = super().prepare()
        if self.config.night.get("start_zero"):
            last = self.actor.network[-1]
            torch.nn.init.uniform_(last.weight[:sizes[1]], -1e-3, 1e-3)
            torch.nn.init.zeros_(last.bias[:sizes[1]])
            if hasattr(self, "target_actor"):
                self.target_actor.load_state_dict(self.actor.state_dict())
        return sizes


class Band:
    """The charge outside night["band"] as a Lagrangian constraint (draft of .planning/cmdp.md)."""

    REWARD_SIZE = 2

    def prepare(self):
        self.band = self.config.night["band"]
        self.multiplier = self.band["multiplier"]
        return super().prepare()

    def outside(self, collector, obs):
        soc, (low, high) = obs.bess_soc[:, collector.target], self.band["limits"]
        return (low - soc).relu() + (soc - high).relu()

    def reward(self, collector, rewards, before, after, ended):
        base, outside = super().reward(collector, rewards, before, after, ended), self.outside(collector, after)
        gap = float((outside - self.band["budget"])[before.active].sum()) / len(outside)
        self.multiplier = max(0., self.multiplier + self.band["rate"] * gap)
        self.replay_rewards = torch.stack((base, outside), dim=1)
        return base - self.multiplier * outside

    def update(self, batch):
        base, outside = batch["reward"].split(1, dim=1)
        return super().update(batch | {"reward": base - self.multiplier * outside})

    def episode_log(self, lane, steps):
        return {"soc_multiplier": self.multiplier}

    def validation_reward(self, collector, rewards, before, after):
        self.validation_outside += float(self.outside(collector, after)[before.active].sum())
        return rewards

    def evaluate(self, *, actor=None):
        self.validation_outside = 0.
        result = super().evaluate(actor=actor)
        rows = result["monthly"]
        gap = self.validation_outside / sum(row["steps"] for row in rows) - self.band["budget"]
        cost = sum(row["raw_cost"] for row in rows)
        return result | {"score": feasible_score(cost, gap), "specialist_cost": cost, "soc_budget_gap": gap}


def trainer(settings):
    """The trainer of settings["night"]; also rebuilds it from a checkpoint."""
    night = settings["night"]
    module, algorithm = ALGORITHMS[night["algorithm"]]
    if night["design"] == "mpc":
        module = RESIDUAL[night["algorithm"]]
        config = module.Config(settings)
        base = type(module.trainer(settings))
        return type("NightResidual", (Night, base), {})(config)
    parent = DirectAgent if night["design"] == "direct" else HoldAgent
    parts = (Night, Band, parent, algorithm) if night.get("band") else (Night, parent, algorithm)
    return type("NightAgent", parts, {})(module.Config(settings))
