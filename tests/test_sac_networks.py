import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from controllers.sac import Config
from controllers.common.actions import ActivePowerActions, bess_actions
from controllers.common.architectures import MLP
from controllers.sac.networks import Actor
from controllers.common.networks import Critic
from controllers.common.observation import FEATURE_NAMES
from controllers.sac.train import SACTrainer


ROOT = Path(__file__).resolve().parents[1]
BESS = json.loads((ROOT / "data/switzerland/5bus_v3/devices.json").read_text())["bess"][0]


def make_actor(settings):
    """Actor of the given SAC settings, as SACTrainer.prepare builds it; returns actor, config and input size."""
    config = Config(settings)
    actions = bess_actions(BESS, 1000, config)
    size = config.history_steps * (len(FEATURE_NAMES) + 1) if config.flatten else len(FEATURE_NAMES)
    actor = Actor(config.network, size, actions.action_space.shape[0], config)
    if isinstance(actions, ActivePowerActions):
        actor.power_actions = actions
    return actor, config, size


def batch(architecture, count=4):
    if architecture == "mlp":
        return torch.from_numpy(np.stack([np.linspace(-1, 1, 648, dtype=np.float32)] * count))
    return {"history": torch.from_numpy(np.linspace(-1, 1, 640, dtype=np.float32).reshape(1, 8, 80).repeat(count, 0)),
            "mask": torch.tensor([[False] * 5 + [True] * 3] * count)}


class SACNetworksTest(unittest.TestCase):
    def test_total_power_bounds_and_gradient_use_latest_soc(self):
        soc = torch.tensor([0.1, 0.15, 0.5, 0.95, 1.0])
        history = torch.zeros(5, 8, len(FEATURE_NAMES))
        history[:, -1, FEATURE_NAMES.index("soc_frac")] = soc
        mask = torch.ones(5, 8, dtype=torch.bool)
        for arch in ("mlp", "gru"):
            obs = torch.cat((history.flatten(1), mask), 1) if arch == "mlp" else {"history": history, "mask": mask}
            policy = SimpleNamespace(actor=make_actor({"action_mode": "p_soc", "architecture": arch, "dt_h": 0.25})[0])
            u = torch.ones(5, 1, requires_grad=True)
            low, high = (policy.actor.project(obs, x).flatten() * 40 for x in (-u, u))
            torch.testing.assert_close(low, torch.tensor([0., -19., -40., -40., -40.]))
            torch.testing.assert_close(high, torch.tensor([40., 40., 40., 5 / 0.2375, 0.]))
            sampled, log_prob = policy.actor(obs)
            self.assertTrue(((sampled.flatten() * 40 >= low) & (sampled.flatten() * 40 <= high)).all())
            self.assertTrue(torch.isfinite(log_prob).all())
            high.sum().backward()
            self.assertTrue((u.grad > 0).all())
            policy.actor.power_actions.zero_centered = True
            for value, expected in [(-u, low), (u, high), (u * 0, soc * 0)]:
                torch.testing.assert_close(policy.actor.project(obs, value).flatten() * 40, expected)

    def test_optimizer_groups_and_positive_learnable_alpha_reset_with_networks(self):
        trainer = SACTrainer()
        trainer.architecture(4, 2)
        self.assertAlmostEqual(trainer.alpha.item(), trainer.config.alpha, places=6)
        self.assertEqual(trainer.target_entropy, -2)
        for name, parameters in (("actor", trainer.actor.parameters()),
                                 ("critic", trainer.critic.parameters()), ("alpha", [trainer.log_alpha])):
            optimized = {id(p) for group in getattr(trainer.optimizer, name).param_groups for p in group["params"]}
            self.assertEqual(optimized, {id(p) for p in parameters})
            self.assertTrue(optimized.isdisjoint({id(p) for p in trainer.target.parameters()}))
        before = trainer.alpha.item()
        trainer.optimizer.alpha.zero_grad()
        (-trainer.log_alpha).backward()
        trainer.optimizer.alpha.step()
        self.assertGreater(trainer.alpha.item(), before)
        self.assertTrue(all(p.grad is None for p in trainer.actor.parameters()))
        trainer.architecture(4, 2)
        self.assertAlmostEqual(trainer.alpha.item(), trainer.config.alpha, places=6)
        self.assertEqual(len(trainer.optimizer.alpha.state), 0)

    def test_actor_twin_critics_shapes_gradients_and_independence(self):
        for architecture in ("mlp", "gru"):
            with self.subTest(architecture=architecture):
                actor, config, size = make_actor({"architecture": architecture, "action_mode": "per_phase"})
                controller = SimpleNamespace(actor=actor)
                critics = [Critic(config.network, size, 6, config) for _ in range(2)]
                observations = batch(architecture)
                actions, log_prob = controller.actor(observations)
                deterministic, _ = controller.actor(observations, deterministic=True)
                torch.testing.assert_close(controller.actor.deterministic_action(observations), deterministic,
                                           rtol=0, atol=0)
                values = [critic(observations, actions) for critic in critics]
                self.assertEqual(actions.shape, (4, 6))
                self.assertEqual(log_prob.shape, (4, 1))
                self.assertTrue(torch.all(actions.abs() <= 1))
                self.assertEqual([tuple(value.shape) for value in values], [(4, 1), (4, 1)])
                parameters = [list(controller.actor.parameters()), *(list(c.parameters()) for c in critics)]
                pointers = [{p.data_ptr() for p in group} for group in parameters]
                self.assertTrue(all(pointers[i].isdisjoint(pointers[j]) for i in range(3) for j in range(i)))
                (sum(value.square().mean() for value in values) + log_prob.mean()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for group in parameters for p in group))

    def test_actor_log_probability_remains_finite_when_tanh_saturates(self):
        actor = Actor(MLP, 4, 2, SimpleNamespace(hidden_sizes=[]))
        with torch.no_grad():
            actor.network[0].weight.zero_()
            actor.network[0].bias.copy_(torch.tensor([1000., -1000., 0., 0.]))
        action, log_prob = actor(torch.zeros(3, 4), deterministic=True)
        self.assertTrue(torch.isfinite(log_prob).all())
        torch.testing.assert_close(action, torch.tensor([[1., -1.]] * 3))


if __name__ == "__main__":
    unittest.main()
