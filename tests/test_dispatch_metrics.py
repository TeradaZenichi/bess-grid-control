"""Requested against executed BESS dispatch: metrics of compare_grid and the residual command construction."""
from pathlib import Path
import unittest

import numpy as np
import torch
from powerflow_torch_environment import MicrogridEnv, elements, load_case

from controllers.base import Config
from controllers.episodes import split_episodes
from controllers.mpc.grid import EconomicMPC
from controllers.residual_sac.collector import ResidualCollector
from tools import compare_grid


ROOT = Path(__file__).resolve().parents[1]
CASE = load_case(ROOT / "data/switzerland/5bus_v3/config.json")
BESS = CASE.bess[0].config
TRANSFER = 2 * (1 - BESS["inverter_efficiency"])


def execute(command, soc=0.5):
    """Run (lanes, 3, 2) commands through the Torch battery model of b1."""
    battery = elements.BESS([BESS], [[True] * 3], device="cpu", dtype=torch.float64)
    point = battery.operate(torch.full((len(command),), soc, dtype=torch.float64), torch.tensor(command[..., 0]),
                            torch.tensor(command[..., 1]), CASE.dt_h)
    return point.active_kw.numpy(), point.reactive_kvar.numpy(), point.inverter_loss_kw.numpy()


class DispatchStepTest(unittest.TestCase):
    def test_feasible_command_is_executed_as_requested(self):
        command = np.array([[[4.0, 1.0], [4.0, -1.0], [4.0, 0.0]]])
        p, q, loss = execute(command)
        step = compare_grid.dispatch_step(command[..., 0].sum(axis=1), command, p, q, loss, TRANSFER, CASE.dt_h)
        self.assertEqual(step["construction_kw"][0], 0.0)
        self.assertLess(step["deviation_kw"][0], 1e-9)
        self.assertFalse(step["saturated"][0])
        self.assertEqual(step["transfer_kwh"][0], 0.0)

    def test_saturating_command_is_flagged_and_measured(self):
        command = np.array([[[30.0, 10.0], [-30.0, 0.0], [20.0, -10.0]]])  # beyond the 16.7 kVA of a phase
        p, q, loss = execute(command)
        step = compare_grid.dispatch_step(np.array([20.0]), command, p, q, loss, TRANSFER, CASE.dt_h)
        self.assertTrue(step["saturated"][0])
        self.assertAlmostEqual(step["deviation_kw"][0], abs(p.sum() - 20.0))
        moved = min(p.clip(0).sum(), (-p).clip(0).sum())
        self.assertAlmostEqual(step["transfer_kwh"][0], moved * CASE.dt_h)
        self.assertAlmostEqual(step["transfer_loss_kwh"][0], TRANSFER * moved * CASE.dt_h)
        self.assertAlmostEqual(step["q_loss_kwh"][0] + step["transfer_loss_kwh"][0], loss[0] * CASE.dt_h)
        self.assertGreater(step["q_loss_kwh"][0], 0.0)


class ResidualCommandTest(unittest.TestCase):
    def test_limit_after_phase_saturation(self):
        collector = object.__new__(ResidualCollector)
        env = collector.env = MicrogridEnv(CASE, num_envs=3)
        mpc = collector.mpc = EconomicMPC(CASE, BESS, {})
        collector.target, collector.residual = 0, 1.
        collector.high = torch.tensor([40.] * 3 + [50.] * 3, dtype=env.dtype) / (3 * env.base_kva)
        collector.low = -collector.high
        index, soc = torch.arange(3), torch.full((3, 1), .5, dtype=env.dtype)
        collector.base = torch.zeros(3, dtype=env.dtype)
        actions = torch.tensor([[-1., 1., 1., 0., 0., 0.], [1., -1., -1., 0., 0., 0.], [.2, -.2, 0., .1, 0., 0.]])
        raw = collector.command(actions, index, soc)
        self.assertGreater(execute(raw.numpy() * env.base_kva)[0][0].sum(), 1.)
        mpc.set_limits(dict(start=CASE.timestamps[0], steps=3, p_min_kw=0, p_max_kw=0))
        np.testing.assert_allclose(mpc.act(index.tolist(), soc[:, 0].tolist()), 0.)
        safe = collector.command(actions, index, soc)
        torch.testing.assert_close(safe[2], raw[2])
        np.testing.assert_allclose(execute(safe.numpy() * env.base_kva)[0].sum(axis=1), 0., atol=1e-6)

    def test_zero_correction_is_the_economic_mpc_split_over_the_phases(self):
        collector = object.__new__(ResidualCollector)
        collector.residual, collector.base = 1.0, torch.tensor([12.0, -9.0], dtype=torch.float64)
        collector.low, collector.high = torch.full((6,), -0.5, dtype=torch.float64), torch.full((6,), 0.5, dtype=torch.float64)
        collector.env = type("Env", (), {"dtype": torch.float64, "base_kva": 100.0})()
        command = collector.correct(torch.zeros(2, 6), torch.tensor([0, 1])).numpy() * 100.0
        np.testing.assert_allclose(command[..., 0], [[4.0] * 3, [-3.0] * 3])  # EconomicMPC.act: power / 3 per phase
        np.testing.assert_allclose(command[..., 1], 0.0)

    def test_correction_keeps_the_requested_net_power(self):
        collector = object.__new__(ResidualCollector)
        collector.residual, collector.base = 1.0, torch.tensor([12.0], dtype=torch.float64)
        collector.low, collector.high = torch.full((6,), -0.5, dtype=torch.float64), torch.full((6,), 0.5, dtype=torch.float64)
        collector.env = type("Env", (), {"dtype": torch.float64, "base_kva": 100.0})()
        command = collector.correct(torch.tensor([[1.0, -0.3, 0.2, 0.5, -1.0, 0.0]]), torch.tensor([0])).numpy() * 100.0
        self.assertAlmostEqual(command[0, :, 0].sum(), 12.0)  # construction error zero before the environment limits


class EvaluateDispatchTest(unittest.TestCase):
    def test_compare_grid_reports_dispatch_metrics_on_a_short_window(self):
        config = Config.controller("mpc")
        window = dict(split_episodes(CASE)[1][0], episode_steps=8)

        def controlled(name, case, bess, scaling):
            def act(m):
                lanes = len(m["index"])
                act.base = np.full(lanes, 6.0)  # net power of a hypothetical base controller (kW)
                command = np.zeros((lanes, 3, 2))
                command[..., 0] = [30.0, -30.0, 6.0] if name == "saturating" else [2.0, 2.0, 2.0]
                command[..., 1] = [10.0, 0.0, -10.0] if name == "saturating" else 0.0
                return command
            return act

        original, compare_grid.policy = compare_grid.policy, controlled
        try:
            rows = {name: compare_grid.evaluate(name, CASE, config, BESS, [window])[0] for name in ("saturating", "feasible")}
        finally:
            compare_grid.policy = original
        self.assertEqual([rows[name]["controller"] for name in rows], ["saturating", "feasible"])
        self.assertEqual(rows["saturating"]["saturation_time_pct"], 100.0)
        self.assertGreater(rows["saturating"]["net_error_max_kw"], 0.0)
        self.assertGreater(rows["saturating"]["transfer_kwh"], 0.0)
        self.assertEqual(rows["feasible"]["saturation_time_pct"], 0.0)
        self.assertLess(rows["feasible"]["net_error_max_kw"], 1e-9)
        self.assertEqual(rows["feasible"]["construction_error_max_kw"], 0.0)
        self.assertAlmostEqual(rows["feasible"]["net_error_kwh"], 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
