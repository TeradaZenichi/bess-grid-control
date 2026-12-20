"""TD3 and PPO, direct and residual: a few training steps through the SAC lanes, then the saved policy in compare_grid."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from optuna.trial import FixedTrial

from controllers import mpc, ppo, residual_ppo, residual_td3, td3
from controllers.base import Config as BaseConfig, shared_case
from controllers.episodes import split_episodes
import tools.compare_grid as compare_grid


SHORT = {"num_envs": 2, "num_training_episodes": 2, "cpu_threads": 1, "batch_size": 2}
SETTINGS = {td3: {"warmup_steps": 1, "learning_starts": 2, "update_every": 1, "policy_delay": 2},
            ppo: {"rollout_steps": 2, "epochs": 2}}
CASES = (  # package, algorithm settings, objective settings
    (td3, td3, {"reward_term": "node_cost"}), (td3, td3, {"reward_term": "unbalance", "architecture": "gru"}),
    (ppo, ppo, {"reward_term": "node_cost"}), (ppo, ppo, {"reward_term": "unbalance", "architecture": "gru"}),
    (residual_td3, td3, {"variant": "cmdp"}), (residual_ppo, ppo, {"variant": "cmdp"}),
)


class AlgorithmTest(unittest.TestCase):
    def test_td3_target_starts_at_residual_actor(self):
        trainer = residual_td3.trainer(SHORT)
        trainer.prepare()
        torch.testing.assert_close(trainer.actor.state_dict(), trainer.target_actor.state_dict())

    def test_td3_search_includes_actor_lr(self):
        trainer = td3.trainer(SHORT)
        trial = FixedTrial(dict(actor_lr=.0007, critic_lr=.0004, one_minus_gamma=.001, replay_buffer_size=20000))
        with patch.object(trainer, "train", return_value={"score": 1}), patch.object(FixedTrial, "study", create=True):
            trainer.hpo(trial)
        self.assertEqual(trainer.config.actor_lr, .0007)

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
