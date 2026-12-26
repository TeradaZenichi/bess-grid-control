"""Reward replayed by ValueAnalytic against the reward of the environment, for the same actions."""
from types import SimpleNamespace
import torch
from .run import build, SHORT
from . import variants

ALL = ("economic", "voltage", "unbalance", "overload")
trainer = build("td3", ["ValueAnalytic"], dict(objectives=ALL, seed=1, update_every=10**9) | SHORT | dict(warmup_steps=10**9, num_training_episodes=13))
trainer.REWARD_SIZE = 3
trainer.episodes = [w | {"episode_steps": 60} for w in trainer.episodes]
trainer.validation = [w | {"episode_steps": 2} for w in trainer.validation]
def reward(self, collector, rewards, before, after, ended):
    total = super(variants.ValueAnalytic, self).reward(collector, rewards, before, after, ended)
    self.replay_rewards = torch.stack((before.index.double(), before.bess_soc[:, collector.target], total), dim=1)
    return total
variants.ValueAnalytic.reward = reward
torch.manual_seed(1)
_, size, scopes = trainer.prepare()
queues = trainer.episode_queues(13)
trainer.collector = trainer.COLLECTOR(trainer, 13, scopes, training=True)
trainer.replay = trainer.memory(size, 13)
list(trainer.collect(queues, SimpleNamespace(update=lambda n: None)))
batch = trainer.replay.sample([len(b) for b in trainer.replay])
stored = batch["reward"][:, 2]
batch["reward"] = batch["reward"][:, :2]
with torch.no_grad():
    replayed, following = trainer.play(batch, SimpleNamespace(deterministic_action=lambda state: batch["action"]))
gap = (replayed[:, 0] - stored).abs()
print("reward: mean size", float(stored.abs().mean()), "gap median", float(gap.median()), "max", float(gap.max()))
print("next SoC gap max", float((following - batch["next_state"]).abs().max()))
