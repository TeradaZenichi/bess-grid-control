"""Paired checkpoint experiment for ValueAnalytic. Run with .legacy on PYTHONPATH."""
from copy import copy, deepcopy
from types import SimpleNamespace

import torch

from .run import OUTPUT, build
from .variants import ValueAnalytic, structured, FEATURE_NAMES


DEST = OUTPUT / "future_check"
MODES = ("soc", "detached", "full")
STEPS = (54, 108, 162, 216)


class Future(ValueAnalytic):
    """Rebuild the electrical features at t+1, keeping the replayed load forecast."""
    mode = "soc"

    def reward(self, collector, rewards, before, after, ended):
        self.preview[before.index] = after.ev_setpoint_pu * collector.env.base_kva
        return super().reward(collector, rewards, before, after, ended)

    def play(self, batch, actor):
        reward, following = super().play(batch, actor)
        if self.mode == "soc":
            return reward, following
        c, model = copy(self.collector), self.model()
        env, b = c.env, self.battery
        index, soc = batch["reward"].double().split(1, dim=1)
        t = index[:, 0].long()
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.mode == "full"):
            command = structured(actor.deterministic_action(batch["state"]), soc, b, env.dt)
            point = b.operate(soc, command[:, None, :, 0], command[:, None, :, 1], env.dt)
            power = torch.stack((point.active_kw, point.reactive_kvar), dim=-1)
            pv = env.pv_available[t]
            held = env.sim.pv.operating_point(pv, torch.zeros_like(pv), pv, torch.ones_like(pv))
            request = torch.stack((held.generation_kw, held.reactive_kvar), dim=-1)
            ev = self.preview[t] if "preview" not in batch else batch["preview"]
            v, _ = env.sim.solve(env.loads[t+1], power, ev, request, env.pv_available[t+1], None)
            if not v.converged.all():
                raise RuntimeError("Next flow did not converge")
            obs = SimpleNamespace(voltage_pu=v.voltage_pu, branches=model.view(v.voltage_pu),
                                  previous_bess_pu=power / env.base_kva, bess_soc=point.soc,
                                  rates=env.prices[t+1], index=t+1)
            c.forecast = following.new_zeros((len(t), 24))
            features = c.features(obs)
        start = -self.config.history_steps - len(FEATURE_NAMES)
        following[:, start:self.column] = features[:, :17]
        following[:, self.column+1:self.column+7] = features[:, 18:24]
        return reward, following


def prepare(seed):
    folder = OUTPUT / f"va_EVUO_s{seed}"
    saved = torch.load(folder / "actor.pt", weights_only=False, map_location="cpu")
    base = build("td3", [], saved["settings"] | dict(cpu_threads=3, learning_starts=10**9))
    trainer = type("Test", (Future, type(base)), {})(base.config)
    torch.manual_seed(seed)
    _, size, scopes = trainer.prepare()
    trainer.actor.load_state_dict(saved["actor"])
    trainer.critic.load_state_dict(saved["critic"])
    trainer.target.load_state_dict(saved["critic"])
    return trainer, size, scopes


def train(seed):
    trainer, size, scopes = prepare(seed)
    windows = [w | dict(episode_steps=193) for w in trainer.episodes]
    trainer.collector = trainer.COLLECTOR(trainer, len(windows), scopes, training=True)
    trainer.preview = torch.empty_like(trainer.model().ev)
    trainer.replay = trainer.memory(size, len(windows))
    list(trainer.collect([[w] for w in windows], SimpleNamespace(update=lambda n: None)))
    counts = [len(b) for b in trainer.replay]
    print(seed, "samples", sum(counts), flush=True)
    actors = {"best": deepcopy(trainer.actor.state_dict())}
    actors["last"] = torch.load(OUTPUT / f"va_EVUO_s{seed}" / "last.pt", weights_only=False, map_location="cpu")["actor"]
    for mode in MODES:
        t = prepare(seed)[0]
        t.mode, t.collector, t.preview = mode, trainer.collector, trainer.preview
        t.step_model, t.battery, t.idle = trainer.step_model, trainer.battery, trainer.idle
        trainer.replay.first.generator.manual_seed(seed)
        for i in range(1, STEPS[-1]+1):
            batch = trainer.replay.sample(counts)
            loss = t.update(batch)
            if i in STEPS:
                actors[f"{mode}_{i}"] = deepcopy(t.actor.state_dict())
                print(seed, mode, i, float(loss["critic_loss"]), flush=True)
        del t
    torch.save(actors, DEST / f"actors_{seed}.pt")


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    for seed in (41, 40):
        train(seed)
