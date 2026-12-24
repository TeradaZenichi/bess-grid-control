"""SAC training on the batched Torch environment."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timezone
from itertools import cycle, islice
import json
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import optuna
import torch
from torch import nn
from torch.optim.swa_utils import get_ema_multi_avg_fn
from tqdm import tqdm

from . import Config
from .actions import ActivePowerActions, bess_actions
from .networks import Actor, Critic
from .observation import FEATURE_NAMES
from .torch_collection import TorchCollector, stack_states
from .torch_replay import TorchReplayPool
from ..base import shared_case
from ..episodes import split_episodes
from ..normalization import ObservationScaling
from ..objectives import Objectives


def terminal_settlement(bess, soc, buy_price, sell_price):
    """Settle missing energy as an import and surplus as an export at the closing tariffs."""
    deficit = (bess["soc_init_frac"] - soc) * bess["e_cap_kwh"]
    return max(deficit, 0.0) / bess["eta_charge"] * buy_price + min(deficit, 0.0) * bess["eta_discharge"] * sell_price


class SACTrainer:
    """SAC on the batched Torch environment; specialists define the objective through the hooks below."""

    ACTION_MODE = None  # None keeps config.action_mode
    FEATURES = FEATURE_NAMES  # observation features of one step
    COLLECTOR = TorchCollector  # Torch lanes of training and validation
    REWARD_SIZE = 1
    LOSSES = ("critic_loss", "actor_loss", "alpha_loss", "alpha")  # means per episode in training.jsonl

    def __init__(self, config=None):
        self.config = config if config is not None else Config()
        self.device = torch.device(self.config.device)
        torch.set_num_threads(self.config.cpu_threads)
        self.case = shared_case(self.config.case_path)
        self.episodes, self.validation = split_episodes(self.case)
        self.optuna_trial, self.prune = None, False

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

    def objective(self):
        """Reward terms {term: CHF per unit} of the specialist (controllers.objectives)."""
        return self.objectives.select(self.config.objectives)

    def scopes(self):
        """Reward scopes of the Torch environment."""
        return {self.config.bess_id: self.objectives.scope(self.objective())}

    def initial_soc(self, lanes):
        """SoC of each training lane at reset; lanes left out keep the case value."""
        return {}

    def reward(self, collector, rewards, before, after, ended):
        """Training reward of one step from the environment reward (one value per lane)."""
        return rewards

    def episode_log(self, lane, steps):
        """Extra fields of each training episode row (training.jsonl)."""
        return {}

    def settlement(self, soc, buy, sell):
        """Cost added at the end of a validation window."""
        return 0.0

    def run_name(self):
        """Default trial name: the UTC start time."""
        return datetime.now(timezone.utc).strftime("trial_%Y%m%d_%H%M%S_%f")

    def train(self, *, trial=None):
        """Train on chronological blocks and score the actor on held-out windows."""
        config = self.config
        started, validation_wait = perf_counter(), 0.0
        trial = trial or self.run_name()
        output = config.output_path(trial)
        output.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(config.seed)
        input_size, action_size, scopes = self.prepare()
        queues = self.episode_queues(max(1, min(config.num_envs, len(self.episodes), config.num_training_episodes)))
        self.collector = self.COLLECTOR(self, len(queues), scopes, training=True)
        self.validator = self.COLLECTOR(self, len(self.validation), scopes)
        self.replay = self.memory(action_size, len(queues))

        self.checkpoint, self.best = output / "actor.pt", None
        pending, validated_version, validated_steps = None, 0, 0
        steps = sum(max(1, window["episode_steps"] - 1) for queue in queues for window in queue)
        with ThreadPoolExecutor(max_workers=1) as executor, \
                tqdm(total=steps, desc="Training transitions", unit="step", position=1, leave=False) as progress:
            rows = self.collect(queues, progress)
            for episode, (row, version) in enumerate(tqdm(rows, total=config.num_training_episodes,
                                                          desc="Train episodes"), 1):
                steps_done = getattr(self, "critic_updates", version)
                row.update(episode=episode, total_updates=version, critic_updates=steps_done,
                           actor_updates=steps_done // getattr(config, "policy_delay", 1))
                with (output / "training.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                if self.prune:
                    raise optuna.TrialPruned()
                if not version:
                    continue
                recent = row["total_steps"] - validated_steps < config.validate_every and episode < config.num_training_episodes
                if version == validated_version or (validated_version and recent):
                    pending = executor.submit(self._reuse, output, pending, episode, row["total_steps"])
                    continue
                if pending is not None:
                    wait = perf_counter()
                    pending.result()
                    validation_wait += perf_counter() - wait
                pending = executor.submit(self._validate, output, deepcopy(self.actor).eval(),
                                          deepcopy(self.critic.state_dict()), episode, row["total_steps"])
                validated_version, validated_steps = version, row["total_steps"]
            if pending is not None:
                wait = perf_counter()
                pending.result()
                validation_wait += perf_counter() - wait

        result = {"status": "trained" if self.best else "episodes_ready", "score": self.best and self.best["score"],
                  "elapsed_seconds": perf_counter() - started, "validation_wait_seconds": validation_wait,
                  "episodes": self.episodes, "validation": self.validation, "evaluation": self.best,
                  "input_size": input_size, "action_size": action_size, "num_envs": len(queues),
                  "replay_memory_bytes": self.replay.memory_bytes, "settings": deepcopy(vars(config)),
                  "trial": trial, "output_path": str(output), "checkpoint": str(self.checkpoint) if self.best else None}
        result["settings"]["objectives"] = list(config.objectives)
        (output / "initialization.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        return result

    def prepare(self):
        """Build the BESS action map and fresh networks; return input size, action size and reward scopes."""
        config = self.config
        self.bess = next(item.config for item in self.case.bess if item.id == config.bess_id)
        self.scaling = ObservationScaling.from_case(self.case, self.bess["bus"])
        self.objectives = Objectives(config, self.case, self.bess)
        config.dt_h = self.case.dt_h
        config.action_mode = self.ACTION_MODE or config.action_mode
        self.actions = bess_actions(self.bess, self.scaling.s_base_kva, config)
        action_size = self.actions.action_space.shape[0]
        input_size = config.history_steps * (len(self.FEATURES) + 1) if config.flatten else len(self.FEATURES)
        self.architecture(input_size, action_size)
        return input_size, action_size, self.scopes()

    def memory(self, action_size, lanes):
        """Transitions kept for the updates: one chronological replay ring per lane."""
        return TorchReplayPool(self.config, len(self.FEATURES), action_size, lanes,
                               device=self.device, reward_size=self.REWARD_SIZE)

    def episode_queues(self, count):
        """Repeat the training year up to the budget and deal its windows to the lanes in turn."""
        windows = list(islice(cycle(self.episodes), self.config.num_training_episodes))
        return [windows[lane::count] for lane in range(count)]

    @torch.no_grad()
    def sample(self, states, total):
        """Uniform latent actions during warmup, then stochastic actor samples."""
        states = list(states.values())
        warmup = min(len(states), max(0, self.config.warmup_steps - total))
        actions = []
        if warmup:
            latent = np.stack([self.actions.action_space.sample() for _ in range(warmup)])
            latent = torch.as_tensor(latent, device=self.device)
            actions.append(self.actor.project(stack_states(states[:warmup]), latent))
        if warmup < len(states):
            actions.append(self.explore(stack_states(states[warmup:])))
        return torch.cat(actions)

    def explore(self, states):
        """Exploratory actions of the actor after warmup: stochastic samples."""
        return self.actor(states)[0]

    def collect(self, queues, progress):
        """Step all lanes together and yield (episode record, update count) as windows finish."""
        queues = [iter(queue) for queue in queues]
        states, rows, total, updates = {}, {}, 0, 0
        while True:
            resets = {lane: window for lane, queue in enumerate(queues)
                      if lane not in states and (window := next(queue, None)) is not None}
            for lane, window in resets.items():
                self.replay[lane].start_episode()
                rows[lane] = {"start_step": window["start_step"], "steps": 0, "reward_sum": 0.0,
                              "losses": [], "started": perf_counter()}
            states.update(self.collector.reset(resets) if resets else {})
            if not states:
                return
            ids, finished = list(states), []
            actions = self.sample(states, total)
            for lane, action, (state, reward, terminated, truncated) in zip(ids, actions, self.collector.step(ids, actions)):
                total += 1
                row = rows[lane]
                stored = reward if self.REWARD_SIZE == 1 else self.replay_rewards[lane]
                self.replay[lane].add(states[lane], action, stored, state, terminated, truncated)
                if total >= self.config.learning_starts and total % self.config.update_every == 0:
                    row["losses"].append(self.update(self.replay.sample([len(buffer) for buffer in self.replay])))
                    updates += 1
                row["steps"] += 1
                row["reward_sum"] += reward
                states[lane] = state
                if terminated or truncated:
                    del states[lane]
                    row |= self.episode_log(lane, row["steps"])
                    finished.append(rows.pop(lane))
            progress.update(len(ids))
            for row in finished:
                yield self._summary(row, total), updates

    def _summary(self, row, total):
        losses = row.pop("losses")
        row.update(updates=len(losses), total_steps=total, mean_reward=row["reward_sum"] / row["steps"],
                   elapsed_seconds=perf_counter() - row.pop("started"))
        for name in self.LOSSES:
            row["mean_" + name] = float(sum(loss[name] for loss in losses)) / len(losses) if losses else None
        return row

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

    @torch.no_grad()
    def evaluate(self, *, actor=None):
        """Run every validation window at once, one Torch lane per window."""
        actor = self.actor if actor is None else actor
        validator = self.validator
        states = validator.reset(dict(enumerate(self.validation)), full=True)
        reward_sums = [0.0] * len(self.validation)
        bill = torch.zeros(len(self.validation), device=self.device, dtype=torch.float64)
        steps = [0] * len(self.validation)
        with tqdm(total=sum(window["episode_steps"] for window in self.validation), desc="Validation",
                  unit="step", position=2, leave=False) as progress:
            while states:
                ids = list(states)
                actions = actor.deterministic_action(stack_states(states.values()))
                for lane, (state, reward, terminated, truncated) in zip(ids, validator.step(ids, actions)):
                    reward_sums[lane] += float(reward)
                    steps[lane] += 1
                    states[lane] = state
                    if terminated or truncated:
                        del states[lane]
                progress.update(len(ids))
                if self.config.objectives == ("economic",):
                    bill[ids] -= validator.terms["node_cost"][ids]

        soc = validator.env.observe().bess_soc[:, validator.target].tolist()
        monthly = []
        for lane, window in enumerate(self.validation):
            row = {"month": window["month"], "steps": steps[lane], "reward_sum": reward_sums[lane],
                   "mean_reward": reward_sums[lane] / steps[lane]}
            buy, sell = self.case.prices[window["start_step"] + steps[lane] - 1]
            settlement = float(self.settlement(soc[lane], buy, sell))
            if self.config.objectives == ("economic",):
                row.update(bill_chf=float(bill[lane]), wear_chf=-reward_sums[lane] - float(bill[lane]))
            row.update(raw_cost=-reward_sums[lane], terminal_energy_cost=settlement,
                       adjusted_cost=settlement - reward_sums[lane],
                       soc_initial=self.bess["soc_init_frac"], soc_final=soc[lane])
            monthly.append(row)
        score = sum(row["reward_sum"] - row["terminal_energy_cost"] for row in monthly) / sum(steps)
        return {"score": score, "monthly": monthly}

    def _validate(self, output, actor, critic, episode, training_steps):
        current = self.evaluate(actor=actor) | {"episode": episode, "training_steps": training_steps}
        if self.best is None or current["score"] > self.best["score"]:
            temporary = self.checkpoint.with_suffix(".tmp")
            torch.save({"actor": actor.state_dict(), "critic": critic, "settings": vars(self.config),
                        "scaling": vars(self.scaling), "evaluation": current}, temporary)
            temporary.replace(self.checkpoint)
            self.best = current
        return self._record(output, current)

    def _reuse(self, output, previous, episode, training_steps):
        return self._record(output, previous.result() | {"episode": episode, "training_steps": training_steps})

    def _record(self, output, current):
        with (output / "validation.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(current, allow_nan=False) + "\n")
        if self.optuna_trial:
            self.optuna_trial.report(current["score"], current["episode"])
            self.prune = self.optuna_trial.should_prune()
        return current

    def hpo(self, trial):
        """Optuna objective: sample the settings, train, and return the best validation score."""
        config = self.config
        config.gamma = 1 - trial.suggest_float("one_minus_gamma", 5e-4, 5e-3, log=True)
        config.replay_buffer_size = trial.suggest_categorical("replay_buffer_size", [20_000, 50_000, 100_000])
        config.actor_lr = trial.suggest_float("actor_lr", 1e-4, 3e-3, log=True)
        config.critic_lr = trial.suggest_float("critic_lr", 1e-4, 3e-3, log=True)
        vars(config).update(config.network.hpo(trial))
        self.optuna_trial = trial
        return self.train(trial=f"{trial.study.study_name}_trial_{trial.number:03d}")["score"]


if __name__ == "__main__":
    from . import trainer
    trainer().train()
