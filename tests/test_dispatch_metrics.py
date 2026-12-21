"""Requested against executed BESS dispatch: metrics of compare_grid and the residual command construction."""
from pathlib import Path
import unittest

import numpy as np
import torch
from powerflow_torch_environment import elements

from controllers import mpc
from controllers.base import Config, shared_case
from controllers.episodes import split_episodes
from controllers.sac import trainer
from controllers.residual_sac.collector import radial, single
from tools import compare_grid


ROOT = Path(__file__).resolve().parents[1]
CASE = shared_case(ROOT / "data/switzerland/5bus_v3/config.json")
BESS = CASE.bess[0].config
BATTERY = elements.BESS([BESS], [[True] * 3], device="cpu", dtype=torch.float64)
TRANSFER = 2 * (1 - BESS["inverter_efficiency"])


def execute(command, soc=0.5):
    """Run (lanes, 3, 2) commands through the Torch battery model of b1."""
    state = torch.full((len(command),), soc, dtype=torch.float64)
    point = BATTERY.operate(state, *torch.as_tensor(command).unbind(-1), CASE.dt_h)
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
    def test_zero_net_limit_allows_transfer(self):
        act = mpc.policy(CASE, BESS)
        ack = act.set_limits(dict(start=CASE.timestamps[0], steps=1, p_min_kw=0, p_max_kw=0))
        self.assertEqual(ack["status"], "applied")
        base = torch.tensor(act(dict(index=[0], soc=[.5], forecast=np.zeros((1, 96))))[..., 0].sum(1))
        command = radial(torch.ones(1, 5), base, torch.tensor([[.5]]), BATTERY, CASE.dt_h)
        p, q, _ = execute(command.numpy())
        self.assertAlmostEqual(p.sum(), 0.)
        self.assertGreater(abs(p).sum(), 0.)
        self.assertGreater(abs(q).sum(), 0.)

    def test_second_battery_uses_its_own_state(self):
        bess = elements.BESS([BESS | {"e_cap_kwh": 400.0}, BESS], [[True] * 3] * 2, device="cpu", dtype=torch.float64)
        soc, base = torch.tensor([[.5, .11]], dtype=torch.float64), torch.tensor([-3.8], dtype=torch.float64)
        command = radial(torch.ones(1, 5), base, soc[:, 1:], single(bess, 1), CASE.dt_h)
        point = bess.operate(soc, torch.stack((torch.zeros(1, 3), command[..., 0]), 1), torch.stack((torch.zeros(1, 3), command[..., 1]), 1), CASE.dt_h)
        np.testing.assert_allclose(point.active_kw[0, 1], command[0, :, 0], atol=1e-6)
        self.assertGreater(command[..., 0].std(), 0.)

    def test_zero_correction_is_the_economic_mpc_split_over_the_phases(self):
        base = torch.tensor([12., -9.], dtype=torch.float64)
        command = radial(torch.zeros(2, 5), base, torch.full((2, 1), .5), BATTERY, CASE.dt_h)
        np.testing.assert_allclose(command[..., 0], [[4.] * 3, [-3.] * 3])
        np.testing.assert_allclose(command[..., 1], 0.)

    def test_empty_loss_budget_keeps_discharge_flexibility(self):
        soc = torch.tensor([[.11]], dtype=torch.float64)
        base = -(soc[:, 0] - .1) * 100 * .95 / CASE.dt_h
        command = radial(torch.ones(1, 5), base, soc, BATTERY, CASE.dt_h)
        self.assertAlmostEqual(command[..., 0].sum().item(), -3.8)
        self.assertGreater(command[..., 0].std(), 0.)
        self.assertLess(command[..., 1].abs().max(), 1e-6)


class EvaluateDispatchTest(unittest.TestCase):
    def test_sac_and_comparison_settle_the_executed_transformer_power(self):
        agent = trainer({"objectives": ("economic",)})
        _, _, scopes = agent.prepare()
        c = agent.COLLECTOR(agent, 1, scopes)
        window = dict(split_episodes(CASE)[1][5], episode_steps=2)
        c.reset({0: window}, full=True)
        obs = c.env.observe()
        _, _, _, _, info = c.env.step()
        power = -info["branches"].power_kva[0, c.meter, c.columns, 0].sum().item()
        cost = power * obs.rates[0, int(power < 0)].item() * CASE.dt_h
        c.reset({0: window}, full=True)
        c.dispatch = lambda *args: c.env.zero_bess
        c.step([0], torch.zeros(1, 1))
        self.assertAlmostEqual(c.terms["node_cost"][0].item(), -cost)
        self.assertAlmostEqual(c.demand.history[0][-1], power)
        row = compare_grid.evaluate("idle", CASE, Config.controller("mpc"), BESS, [dict(window, episode_steps=1)])[0]
        self.assertAlmostEqual(row["cost"], cost)

    def test_history_subtracts_executed_power_after_clipping(self):
        agent = trainer({"objectives": ("economic",)})
        _, _, scopes = agent.prepare()
        c = agent.COLLECTOR(agent, 1, scopes)
        c.reset({0: dict(split_episodes(CASE)[1][0], episode_steps=3)}, full=True)
        request = c.env.zero_bess.clone()
        request[0, c.target, :, 0] = 30 / c.env.base_kva
        c.dispatch = lambda *args: request
        rates = c.env.observe().rates[0]
        c.step([0], torch.zeros(1, 1))
        p = c.env.observe().previous_bess_pu[0, c.target, :, 0].sum().item() * c.env.base_kva
        self.assertAlmostEqual(p, 40.)
        meter = c.demand.history[0][-1] + p
        self.assertAlmostEqual(-c.terms["node_cost"][0].item(), meter * rates[int(meter < 0)].item() * CASE.dt_h)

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
