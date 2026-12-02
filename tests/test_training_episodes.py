from pathlib import Path
import json
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import pandas as pd
import numpy as np
import torch

from controllers.episodes import split_episodes
from controllers.base import Config
from controllers.sac import Config as SACConfig
from controllers.sac.torch_collection import stack_states
from controllers.sac.train import SACTrainer, terminal_settlement
from controllers.sac.controller import SACController
from powerflow_torch_environment import load_case
from tools.evaluate_controller import evaluate


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "data/switzerland/5bus/config.json"


def temporary_output(directory):
    return patch("controllers.sac.Config.output_path",
                 lambda config, trial: Config.output_path(config, trial, root=directory))


class TrainingEpisodesTest(unittest.TestCase):
    def test_split_covers_every_training_year_row_once_in_chronological_order(self):
        case = load_case(CASE)
        plan, validation = split_episodes(case)
        self.assertEqual(len(plan), 13)
        coverage = np.zeros(len(case.timestamps), dtype=int)
        for windows in (plan, validation):
            self.assertEqual([row["start_step"] for row in windows], sorted(row["start_step"] for row in windows))
            for row in windows:
                coverage[row["start_step"]:row["end_step_exclusive"]] += 1
        times = case.timestamps.tz_convert("Europe/Zurich")
        np.testing.assert_array_equal(coverage, (times.year == 2023).astype(int))
        self.assertEqual(sum(row["episode_steps"] for row in plan), 26976)
        self.assertEqual(sum(row["episode_steps"] for row in validation), 8064)
        for episode in plan:
            start = pd.Timestamp(episode["start"])
            end = pd.Timestamp(episode["end_exclusive"])
            dates = times[episode["start_step"]:episode["end_step_exclusive"]]
            self.assertTrue((dates.year == 2023).all())
            self.assertFalse(((dates.day >= 15) & (dates.day < 22)).any())
            self.assertEqual(start.hour, 0)
            self.assertEqual(end - start, pd.Timedelta(minutes=15 * episode["episode_steps"]))
            self.assertEqual(episode["end_step_exclusive"] - episode["start_step"], episode["episode_steps"])
        self.assertEqual(len(validation), 12)
        for block in validation:
            self.assertEqual(pd.Timestamp(block["start"]).day, 15)
            self.assertEqual(pd.Timestamp(block["end_exclusive"]).day, 22)
            self.assertEqual(block["episode_steps"], 672)

    def test_train_initializes_networks_and_replay_without_stepping(self):
        trainer = SACTrainer()
        with TemporaryDirectory() as directory, temporary_output(directory):
            for architecture in ("mlp", "gru"):
                trainer.config.architecture = architecture
                trainer.config.history_steps = 4
                trainer.config.num_training_episodes = 0
                result = trainer.train()
                self.assertEqual(result["status"], "episodes_ready")
                self.assertIsNone(result["score"])
                self.assertEqual(result["input_size"], 228 if architecture == "mlp" else 56)
                self.assertEqual(result["action_size"], 1)
                self.assertEqual(trainer.validator.count, 12)
                self.assertEqual(trainer.replay.first.total, 0)
                self.assertLess(result["replay_memory_bytes"], 64 * 1024**2)
                output = Path(result["output_path"])
                self.assertEqual(json.loads((output / "initialization.json").read_text()), result)
                self.assertEqual(output.parts[-3:], (result["trial"], architecture, "seed_42"))
                state = trainer.validator.reset(dict(enumerate(trainer.validation)), full=True)[0]
                mask = state[-4:] if architecture == "mlp" else state["mask"]
                self.assertEqual(int(mask.sum()), 1)
                action, _ = trainer.actor(stack_states([state]))
                self.assertEqual(tuple(action.shape), (1, 1))
                self.assertEqual(tuple(trainer.critic.q1(stack_states([state]), action).shape), (1, 1))
                for online, target in zip(trainer.critic.parameters(), trainer.target.parameters()):
                    torch.testing.assert_close(online, target)
                    self.assertNotEqual(online.data_ptr(), target.data_ptr())
                    self.assertFalse(target.requires_grad)

    def test_collection_stops_one_step_early_and_truncates_for_bootstrapping(self):
        trainer = SACTrainer(SACConfig({"num_envs": 1, "num_training_episodes": 1}))
        trainer.episodes = [trainer.episodes[0] | {"episode_steps": 3}]
        trainer.validation = trainer.validation[:1]
        with TemporaryDirectory() as directory, temporary_output(directory):
            for warmup in (1000, 0):
                trainer.config.warmup_steps = warmup
                trainer.train()
                replay = trainer.replay.first
                self.assertEqual(len(replay), 2)
                self.assertEqual(replay.data["terminated"][:2, 0].tolist(), [False, False])
                self.assertEqual(replay.data["truncated"][:2, 0].tolist(), [False, True])
                discount = replay._sample_indices(torch.tensor([0, 1]))["discount"][:, 0]
                torch.testing.assert_close(discount, torch.full((2,), trainer.config.gamma))
                self.assertTrue(torch.isfinite(replay.data["reward"][:2]).all())
                self.assertTrue((replay.data["action"][:2].abs() <= 1).all())

    def test_train_scores_held_out_windows_while_training_continues(self):
        trainer = SACTrainer(SACConfig({"num_envs": 1}))
        trainer.config.num_training_episodes = 4
        trainer.config.learning_starts = trainer.config.batch_size = 2
        trainer.episodes = [window | {"episode_steps": 3} for window in trainer.episodes[:3]]
        trainer.validation = [window | {"episode_steps": steps} for window, steps in zip(trainer.validation, (2, 3))]
        validation_started, training_resumed = Event(), Event()
        snapshots = {}
        evaluate_actor, update_models = trainer.evaluate, trainer.update

        def evaluate_snapshot(*, actor):
            if not validation_started.is_set():
                validation_started.set()
                self.assertTrue(training_resumed.wait(10), "Episode 2 did not update during validation")
            return evaluate_actor(actor=actor)

        def update_during_validation(batch):
            steps = trainer.replay.first.total
            if steps == 3:
                self.assertTrue(validation_started.wait(10), "Episode 1 did not start validation")
            metrics = update_models(batch)
            if steps % 2 == 0:
                snapshots[steps] = {name: {key: value.clone() for key, value in model.state_dict().items()}
                                    for name, model in (("actor", trainer.actor), ("critic", trainer.critic))}
            if steps == 3:
                training_resumed.set()
            return metrics

        with TemporaryDirectory() as directory, temporary_output(directory):
            with patch.object(trainer, "evaluate", evaluate_snapshot), patch.object(trainer, "update", update_during_validation):
                result = trainer.train()
            output = Path(result["output_path"])
            training = [json.loads(row) for row in (output / "training.jsonl").read_text().splitlines()]
            self.assertEqual([(row["steps"], row["updates"]) for row in training], [(2, 1)] + [(2, 2)] * 3)
            self.assertTrue(np.isfinite([row["mean_critic_loss"] for row in training]).all())
            checkpoint = torch.load(result["checkpoint"], weights_only=True, map_location="cpu")
            for name, expected in snapshots[checkpoint["evaluation"]["training_steps"]].items():
                torch.testing.assert_close(checkpoint[name], expected, rtol=0, atol=0)
            self.assertEqual(checkpoint["evaluation"], result["evaluation"])
            validations = [json.loads(row) for row in (output / "validation.jsonl").read_text().splitlines()]
            self.assertEqual([row["episode"] for row in validations], [1, 2, 3, 4])
            self.assertEqual(max(validations, key=lambda row: row["score"]), result["evaluation"])
            trainer.actor = SACController.from_checkpoint(trainer.bess, checkpoint).actor.to(trainer.device)
            self.assertAlmostEqual(trainer.evaluate()["score"], result["score"])
            annual = evaluate({"checkpoint": result["checkpoint"], "step_limit": 2, "output_root": directory})
            self.assertEqual(annual["year"].tolist(), [2024])
            report, = Path(directory).rglob("evaluation.json")
            metadata = json.loads(report.read_text())
            self.assertEqual(metadata["policy_status"], "trained")
            self.assertEqual(metadata["checkpoint_validation"]["score"], result["score"])
        monthly = result["evaluation"]["monthly"]
        self.assertEqual([(row["month"], row["steps"]) for row in monthly], [(1, 2), (2, 3)])
        self.assertAlmostEqual(result["score"], -sum(row["adjusted_cost"] for row in monthly) / 5)
        self.assertEqual(trainer.replay.first.total, 8)

    def test_reuses_validation_until_the_policy_is_updated(self):
        trainer = SACTrainer(SACConfig({"num_envs": 1}))
        trainer.config.num_training_episodes = 4
        trainer.config.batch_size = trainer.config.learning_starts = 2
        trainer.config.update_every = 4
        trainer.episodes = [window | {"episode_steps": 3} for window in trainer.episodes[:4]]
        trainer.validation = [trainer.validation[0] | {"episode_steps": 2}]
        with TemporaryDirectory() as directory, temporary_output(directory), \
                patch.object(trainer, "evaluate", wraps=trainer.evaluate) as evaluate_actor:
            result = trainer.train()
            rows = [json.loads(line) for line in (Path(result["output_path"]) / "validation.jsonl").read_text().splitlines()]
        self.assertEqual(evaluate_actor.call_count, 2)
        self.assertEqual([(row["episode"], row["training_steps"]) for row in rows], [(2, 4), (3, 6), (4, 8)])
        self.assertEqual(rows[1], rows[0] | {"episode": 3, "training_steps": 6})
        self.assertIn(result["evaluation"]["episode"], (2, 4))

    def test_terminal_energy_is_settled_at_closing_buy_and_sell_tariffs(self):
        bess = {"soc_init_frac": 0.5, "e_cap_kwh": 100, "eta_charge": 0.8, "eta_discharge": 0.9}
        for soc, expected in ((0.4, 2.5), (0.5, 0.0), (0.6, -0.45)):
            self.assertAlmostEqual(terminal_settlement(bess, soc, 0.2, 0.05), expected)

    def test_trials_reuse_loaded_case_without_reading_csv_again(self):
        trainer = SACTrainer()
        trainer.config.num_training_episodes = 0
        case, episodes = trainer.case, trainer.episodes
        with TemporaryDirectory() as directory, temporary_output(directory), \
                patch("pandas.read_csv", side_effect=AssertionError("CSV reloaded during trial")):
            for seed in (17, 42):
                trainer.config.seed = seed
                trainer.train()
                self.assertIs(trainer.case, case)
                self.assertIs(trainer.episodes, episodes)
                self.assertIs(trainer.collector.env.case, case)


if __name__ == "__main__":
    unittest.main()
