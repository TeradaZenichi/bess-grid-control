"""Voltage budget and multiplier of the residual CMDP."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from controllers.residual_sac import Config
from controllers.residual_sac.cmdp import ConstrainedResidualSAC, FixedResidualSAC, case_budget, feasible_score
from controllers.residual_sac.residual import ResidualSAC
from controllers.sac.torch_replay import TorchReplayPool
from controllers.sac.train import SACTrainer


def specialist(budget=0.001, multiplier=1000.0, rate=2500.0):
    trainer = object.__new__(ConstrainedResidualSAC)
    trainer.config = SimpleNamespace(multiplier_lr=rate)
    trainer.budget, trainer.multiplier, trainer.excess_sum = budget, multiplier, torch.zeros(2, dtype=torch.float64)
    return trainer


class MultiplierTest(unittest.TestCase):
    def test_replay_uses_current_multiplier_without_changing_samples(self):
        trainer = specialist(rate=0)
        trainer.case, trainer.weight, trainer.updates = SimpleNamespace(dt_h=0.25), 1000, 0
        trainer.loss_cost = lambda *args: 0.5
        collector = SimpleNamespace(terms={"voltage": torch.tensor([-0.004, -0.008])})
        before = SimpleNamespace(active=torch.tensor([True, True]))
        logged = trainer.reward(collector, torch.tensor([-2., -3.]), before, None, None)
        torch.testing.assert_close(logged, torch.tensor([-2.5, -3.5]) / 25)
        config = Config({"replay_buffer_size": 4, "history_steps": 1})
        pool = TorchReplayPool(config, 1, 1, 2, device="cpu", reward_size=trainer.REWARD_SIZE)
        state = torch.zeros(2)
        for lane in range(2):
            pool[lane].add(state, torch.zeros(1), trainer.replay_rewards[lane], state, False, False)
        draw = torch.tensor([1, 0])
        batch = pool._sample_indices(draw, [1, 1])
        expected = torch.tensor([[-0.06, 0.002], [-0.06, 0.001]])
        with patch.object(SACTrainer, "update", side_effect=lambda b: b["reward"]):
            for trainer.multiplier in (0, 2500, 1000):
                target = expected[:, :1] - trainer.multiplier * expected[:, 1:] / 25
                torch.testing.assert_close(trainer.update(batch), target)
        torch.testing.assert_close(batch["reward"], expected)
        torch.testing.assert_close(pool._sample_indices(draw, [1, 1])["reward"], expected)

    def test_other_variants_keep_scalar_rewards(self):
        for cls in (SACTrainer, ResidualSAC, FixedResidualSAC):
            self.assertEqual(cls.REWARD_SIZE, 1)
            self.assertIs(cls.update, SACTrainer.update)

    def test_multiplier_rises_above_and_falls_below_the_budget(self):
        trainer = specialist()
        self.assertAlmostEqual(trainer.update_multiplier(torch.tensor([0.003, 0.001], dtype=torch.float64), torch.tensor([True, True])), 1002.5)
        self.assertAlmostEqual(trainer.update_multiplier(torch.tensor([0.0, 0.0], dtype=torch.float64), torch.tensor([True, True])), 1000.0)

    def test_multiplier_never_goes_below_zero(self):
        trainer = specialist(budget=0.5, multiplier=10.0)
        self.assertEqual(trainer.update_multiplier(torch.tensor([0.0], dtype=torch.float64), torch.tensor([True])), 0.0)

    def test_inactive_lanes_are_left_out(self):
        trainer = specialist()
        trainer.update_multiplier(torch.tensor([0.001, 100.0], dtype=torch.float64), torch.tensor([True, False]))
        self.assertAlmostEqual(trainer.multiplier, 1000.0)
        trainer.update_multiplier(torch.tensor([0.003, 100.0], dtype=torch.float64), torch.tensor([True, False]))
        self.assertAlmostEqual(trainer.multiplier, 1002.5)

    def test_residual_validation_prices_losses_once(self):
        collector = SimpleNamespace(terms={"voltage": torch.tensor([-0.004])})
        before = SimpleNamespace(active=torch.tensor([True]))
        for cls, reward, expected in [(ResidualSAC, -2., -2.5), (FixedResidualSAC, -3., -3.5),
                                      (ConstrainedResidualSAC, -3., -2.5)]:
            trainer = object.__new__(cls)
            trainer.case, trainer.weight, trainer.validation_excess = SimpleNamespace(dt_h=.25), 1000, 0.
            trainer.loss_cost = lambda *args: .5
            value = trainer.validation_reward(collector, torch.tensor([reward]), before, None)
            self.assertAlmostEqual(value.item(), expected)
            self.assertEqual(trainer.settlement(.1, .2, .05), 0.)

    def test_episode_log_reports_the_signed_gap_and_resets(self):
        trainer = specialist()
        for excess in (0.002, 0.004):
            trainer.update_multiplier(torch.tensor([excess, 0.005]), torch.tensor([True, True]))
        row = trainer.episode_log(0, 2)
        self.assertAlmostEqual(row["voltage_excess_mean"], 0.003)
        self.assertAlmostEqual(row["voltage_budget_gap"], 0.002)
        self.assertEqual(row["voltage_budget"], 0.001)
        self.assertEqual(trainer.excess_sum[0], 0)
        self.assertAlmostEqual(trainer.episode_log(1, 2)["voltage_excess_mean"], 0.005)

    def test_feasibility_then_cost(self):
        scores = [feasible_score(0, 0.002), feasible_score(10, 0.001), feasible_score(1000, 0), feasible_score(50, -0.01)]
        self.assertTrue(all(a < b for a, b in zip(scores, scores[1:])))


class BudgetTest(unittest.TestCase):
    def test_budget_of_another_case_or_pending_is_refused(self):
        with self.assertRaises(ValueError):
            case_budget({"case": "case5_v2", "pu_h_per_step": 0.0005}, "case5_v3")
        with self.assertRaises(ValueError):
            case_budget({"case": "case5_v3", "pu_h_per_step": None}, "case5_v3")
        self.assertEqual(case_budget({"case": "case5_v3", "pu_h_per_step": 0.0004}, "case5_v3"), 0.0004)

    def test_settings_travel_with_the_checkpoint(self):
        config = Config({"multiplier_lr": 100.0, "initial_multiplier": 50.0})
        reloaded = Config(vars(config))  # what compare_grid and the trainer rebuild from checkpoint["settings"]
        for name in ("multiplier_lr", "initial_multiplier", "voltage_budget"):
            self.assertEqual(getattr(reloaded, name), getattr(config, name))
        self.assertEqual((Config().multiplier_lr, Config().initial_multiplier), (2500.0, 1000.0))


if __name__ == "__main__":
    unittest.main()
