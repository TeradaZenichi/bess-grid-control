"""TD3 and PPO, direct and residual: a few training steps through the SAC lanes, then the saved policy in compare_grid."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from types import SimpleNamespace
from optuna.trial import FixedTrial

from controllers import hold_ppo, hold_td3, mpc, ppo, residual_ppo, residual_td3, td3
from controllers.base import Config as BaseConfig, shared_case
from controllers.episodes import split_episodes
from controllers.sac.node_cost import past_bill
import tools.compare_grid as compare_grid


SHORT = {"num_envs": 2, "num_training_episodes": 2, "cpu_threads": 1, "batch_size": 2}
SETTINGS = {td3: {"warmup_steps": 1, "learning_starts": 2, "update_every": 1, "policy_delay": 2},
            ppo: {"rollout_steps": 2, "epochs": 2}}
CASES = (  # package, algorithm settings, objective settings
    (td3, td3, {"objectives": ("overload",)}), (ppo, ppo, {"objectives": ("voltage", "unbalance")}),
    (td3, td3, {"objectives": ("economic",)}), (td3, td3, {"objectives": ("economic", "unbalance"), "architecture": "gru"}),
    (ppo, ppo, {"objectives": ("economic",)}), (ppo, ppo, {"objectives": ("economic", "unbalance"), "architecture": "gru"}),
    (residual_td3, td3, {"variant": "cmdp"}), (residual_ppo, ppo, {"variant": "cmdp"}),
    (residual_ppo, ppo, {"variant": "residual", "architecture": "gru"}),
    (hold_td3, td3, {}), (hold_ppo, ppo, {"objectives": ("voltage",)}),
)


class AlgorithmTest(unittest.TestCase):
    def test_past_bill_uses_only_previous_training_days(self):
        case = SimpleNamespace(timestamps=pd.date_range("2023-01-01", periods=5, freq="D", tz="UTC"),
                               prices=np.ones((5, 2)))
        with patch("controllers.mpc.replay.node_load", return_value=np.array([2., 90., 4., 6., 80.])):
            values = past_bill(case, {}, [0, 2, 3], SimpleNamespace(bill=lambda load, *_: load), "UTC")
        np.testing.assert_allclose(values, [0, 2, 2, 3, 4])

    def test_td3_reflects_only_exploration_noise(self):
        trainer = td3.trainer(SHORT | dict(small_init=True, reflect_noise=True))
        trainer.prepare()
        noisy = torch.tensor([-1.2, 0., 1.3])
        torch.testing.assert_close(trainer.actor.bound(noisy), torch.tensor([-.8, 0., .7]))
        torch.testing.assert_close(trainer.target_actor.bound(noisy), noisy.clamp(-1, 1))
        self.assertLessEqual(trainer.actor.network[-1].weight.abs().max().item(), .001)

    def test_td3_target_starts_at_residual_actor(self):
        trainer = residual_td3.trainer(SHORT)
        trainer.prepare()
        torch.testing.assert_close(trainer.actor.state_dict(), trainer.target_actor.state_dict())

    def test_td3_search_includes_actor_lr(self):
        trainer = td3.trainer(SHORT)
        trial = FixedTrial(dict(actor_lr=.0007, critic_lr=.0004, one_minus_gamma=.001, replay_buffer_size=20000, hidden_size=128))
        with patch.object(trainer, "train", return_value={"score": 1}), patch.object(FixedTrial, "study", create=True):
            trainer.hpo(trial)
        self.assertEqual((trainer.config.actor_lr, trainer.config.hidden_sizes), (.0007, [128, 128]))

    def test_short_training_saves_a_policy_that_compare_grid_runs(self):
        config = mpc.Config()
        case = shared_case(config.case_path)
        bess = next(item.config for item in case.bess if item.id == config.bess_id)
        window = [dict(split_episodes(case)[1][0], episode_steps=4)]
        for package, algorithm, objective in CASES:
            with self.subTest(package=package.__name__, **objective):
                trainer = package.trainer(SHORT | SETTINGS[algorithm] | objective)
                trainer.episodes = [episode | {"episode_steps": steps} for episode, steps in zip(trainer.episodes, (5, 3))]
                trainer.validation = [trainer.validation[0] | {"episode_steps": 2}]
                with TemporaryDirectory() as directory, patch.object(type(trainer.config), "output_path",
                        lambda settings, trial: BaseConfig.output_path(settings, trial, root=directory)):
                    result = trainer.train()
                    rows = [json.loads(line) for line in (Path(result["output_path"]) / "training.jsonl").read_text().splitlines()]
                    self.assertEqual(result["status"], "trained")
                    if objective.get("objectives") == ("economic",):
                        month = result["evaluation"]["monthly"][0]
                        self.assertAlmostEqual(month["bill_chf"] + month["wear_chf"], month["raw_cost"])
                    counts = tuple(rows[-1][key] for key in ("total_steps", "total_updates", "critic_updates", "actor_updates"))
                    self.assertEqual(counts, (6, 2, 6, 6) if algorithm is ppo else (6, 5, 5, 2))
                    self.assertEqual(sum(row["updates"] for row in rows), counts[1])
                    if algorithm is ppo:
                        self.assertEqual(len(trainer.replay), 0)
                        self.assertIn('"training_steps": 6', (Path(result["output_path"]) / "validation.jsonl").read_text())
                    losses = [row[f"mean_{name}"] for row in rows for name in trainer.LOSSES if row["updates"]]
                    self.assertTrue(np.isfinite(losses).all())
                    with patch.object(compare_grid, "policy", lambda *_: package.policy(result["checkpoint"])):
                        row = compare_grid.evaluate(package.__name__, case, config, bess, window)[0]
                self.assertEqual(row["steps"], 4)
                self.assertTrue(np.isfinite(row["cost"]))
                self.assertAlmostEqual(row["net_error_max_kw"], 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
