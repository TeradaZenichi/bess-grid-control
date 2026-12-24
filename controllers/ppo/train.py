"""PPO training on the batched Torch environment: rollouts of every lane, GAE and clipped policy updates."""
from collections import deque
from time import perf_counter
from types import SimpleNamespace

import torch
from torch import nn

from . import Config
from .networks import Actor, Value
from .rollout import Rollout, select
from ..sac.actions import ActivePowerActions
from ..sac.torch_collection import stack_states
from ..sac.train import SACTrainer


class PPOTrainer(SACTrainer):
    """Lanes, validation, checkpoints and objective hooks of SACTrainer; specialists put their SAC objective first
    (class NodeCostPPO(NodeCostSAC, PPOTrainer)). One update after rollout_steps steps of every lane."""

    LOSSES = ("policy_loss", "value_loss", "entropy", "clip_fraction")

    def __init__(self, config=None):
        super().__init__(config if config is not None else Config())

    def architecture(self, input_size, action_size):
        self.actor = Actor(self.config.network, input_size, action_size, self.config)
        if isinstance(getattr(self, "actions", None), ActivePowerActions):
            self.actor.power_actions = self.actions
        self.critic = Value(self.config.network, input_size, self.config)
        self.actor.to(self.device)
        self.critic.to(self.device)
        self.optimizer = SimpleNamespace(
            actor=torch.optim.Adam(self.actor.parameters(), lr=self.config.actor_lr),
            critic=torch.optim.Adam(self.critic.parameters(), lr=self.config.critic_lr),
        )
        self.generator = torch.Generator(device=self.device).manual_seed(self.config.seed)
        self.critic_updates = 0
        return self.actor, self.critic

    def memory(self, action_size, lanes):
        return Rollout(self.config)

    def collect(self, queues, progress):
        """Step all lanes together with the current policy and yield (episode record, update count) as windows finish."""
        queues = [deque(queue) for queue in queues]
        losses = []
        states, rows, total, updates = {}, {}, 0, 0
        while True:
            resets = {lane: queue.popleft() for lane, queue in enumerate(queues) if lane not in states and queue}
            for lane, window in resets.items():
                rows[lane] = {"start_step": window["start_step"], "steps": 0, "reward_sum": 0.0,
                              "started": perf_counter()}
            states.update(self.collector.reset(resets) if resets else {})
            if not states:
                return
            ids, finished = list(states), []
            with torch.no_grad():
                raw, actions = self.actor(stack_states(states.values()))
            for lane, sample, (state, reward, terminated, truncated) in zip(ids, raw, self.collector.step(ids, actions)):
                total += 1
                row = rows[lane]
                stored = reward if self.REWARD_SIZE == 1 else self.replay_rewards[lane]
                self.replay.add(lane, states[lane], sample, stored, state, terminated, truncated)
                row["steps"] += 1
                row["reward_sum"] += reward
                states[lane] = state
                if terminated or truncated:
                    del states[lane]
                    row |= self.episode_log(lane, row["steps"])
                    finished.append(rows.pop(lane))
            progress.update(len(ids))
            if len(self.replay) >= self.config.rollout_steps * self.collector.count or (not states and not any(queues)):
                losses.append(self.update(self.replay.batch(self.device)))
                updates += 1
            for row in finished:
                row["losses"], losses = losses, []  # log each shared rollout once
                yield self._summary(row, total), updates

    @torch.no_grad()
    def advantages(self, batch):
        """GAE per lane in collection order; window ends and the rollout end cut it (truncations still bootstrap)."""
        value, next_value = self.critic(batch["state"]), self.critic(batch["next_state"])
        delta = (batch["reward"] + batch["discount"] * next_value - value).flatten().tolist()
        cut = (batch["terminated"] | batch["truncated"]).flatten().tolist()
        decay, running, advantage = self.config.gamma * self.config.gae_lambda, {}, [0.0] * len(delta)
        for index in reversed(range(len(delta))):
            lane = batch["lane"][index]
            running[lane] = advantage[index] = delta[index] + (0.0 if cut[index] else decay * running.get(lane, 0.0))
        advantage = value.new_tensor(advantage)[:, None]
        return advantage, advantage + value

    def update(self, batch):
        config, actor = self.config, self.actor
        advantage, returns = self.advantages(batch)
        normalized = (advantage - advantage.mean()) / (advantage.std() + 1e-8) if len(advantage) > 1 else advantage
        with torch.no_grad():
            old = actor.log_prob(batch["state"], batch["action"])
        logs = []
        for _ in range(config.epochs):
            order = torch.randperm(len(advantage), generator=self.generator, device=self.device)
            for index in order.split(config.batch_size):
                state = select(batch["state"], index)

                # Clipped policy update
                log_prob = actor.log_prob(state, batch["action"][index])
                ratio = (log_prob - old[index]).exp()
                gain = normalized[index]
                policy_loss = -torch.minimum(ratio * gain, ratio.clamp(1 - config.clip, 1 + config.clip) * gain).mean()
                entropy = -log_prob.mean()  # sample estimate on the squashed actions
                self.optimizer.actor.zero_grad()
                (policy_loss - config.entropy_coef * entropy).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), config.max_grad_norm)
                self.optimizer.actor.step()

                # Value update towards the GAE returns
                value_loss = (self.critic(state) - returns[index]).square().mean()
                self.optimizer.critic.zero_grad()
                value_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), config.max_grad_norm)
                self.optimizer.critic.step()
                clipped = ((ratio - 1).abs() > config.clip).float().mean()
                logs.append(torch.stack((policy_loss.detach(), value_loss.detach(), entropy.detach(), clipped)))
        self.critic_updates += len(logs)
        return dict(zip(self.LOSSES, torch.stack(logs).mean(0)))

    def hpo(self, trial):
        """Optuna objective: sample the settings, train, and return the best validation score."""
        config = self.config
        config.gamma = 1 - trial.suggest_float("one_minus_gamma", 5e-4, 5e-3, log=True)
        config.actor_lr = trial.suggest_float("actor_lr", 1e-4, 3e-3, log=True)
        config.critic_lr = trial.suggest_float("critic_lr", 1e-4, 3e-3, log=True)
        vars(config).update(config.network.hpo(trial))
        self.optuna_trial = trial
        return self.train(trial=f"{trial.study.study_name}_trial_{trial.number:03d}")["score"]
