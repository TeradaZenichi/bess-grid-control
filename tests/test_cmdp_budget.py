"""Voltage budget and multiplier of the residual CMDP."""
from types import SimpleNamespace
import unittest

import torch

from controllers.residual_sac import Config
from controllers.residual_sac.cmdp import ConstrainedResidualSAC, case_budget


def specialist(budget=0.001, multiplier=1000.0, rate=2500.0):
    trainer = object.__new__(ConstrainedResidualSAC)
    trainer.config = SimpleNamespace(multiplier_lr=rate)
    trainer.budget, trainer.multiplier, trainer.excess_sum, trainer.excess_steps = budget, multiplier, 0.0, 0
    return trainer


class MultiplierTest(unittest.TestCase):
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

    def test_episode_log_reports_the_signed_gap_and_resets(self):
        trainer = specialist()
        for excess in (0.002, 0.004):
            trainer.update_multiplier(torch.tensor([excess]), torch.tensor([True]))
        row = trainer.episode_log()
        self.assertAlmostEqual(row["voltage_excess_mean"], 0.003)
        self.assertAlmostEqual(row["voltage_budget_gap"], 0.002)
        self.assertEqual(row["voltage_budget"], 0.001)
        self.assertEqual(trainer.excess_steps, 0)


class BudgetTest(unittest.TestCase):
    def test_budget_of_another_case_or_pending_is_refused(self):
        with self.assertRaises(ValueError):
            case_budget({"case": "case5_v2", "pu_h_per_step": 0.0005}, "case5_v3")
        with self.assertRaises(ValueError):
            case_budget({"case": "case5_v3", "pu_h_per_step": None}, "case5_v3")
        self.assertEqual(case_budget({"case": "case5_v3", "pu_h_per_step": 0.0004}, "case5_v3"), 0.0004)

    def test_settings_travel_with_the_checkpoint(self):
        config = Config({"residual": 0.5, "multiplier_lr": 100.0, "initial_multiplier": 50.0})
        reloaded = Config(vars(config))  # what compare_grid and the trainer rebuild from checkpoint["settings"]
        for name in ("residual", "multiplier_lr", "initial_multiplier", "voltage_budget"):
            self.assertEqual(getattr(reloaded, name), getattr(config, name))
        self.assertEqual(Config().residual, 1.0)
        self.assertEqual((Config().multiplier_lr, Config().initial_multiplier), (2500.0, 1000.0))


if __name__ == "__main__":
    unittest.main()
