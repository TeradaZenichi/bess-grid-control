import json
import unittest

import numpy as np
import pandas as pd
from opendss_environment import Action, EnvironmentConfig, MicrogridEnv, PhaseAction, TotalAction
from powerflow_torch_environment import MicrogridEnv as TorchEnv, NamedEnvironment

from controllers.base import ROOT
from controllers.mpc.node_cost import plan
from controllers.mpc.tools.named import NodeCostMPC
from tests.test_sac_observation import sample


CASE = ROOT / "data/switzerland/5bus_v3/config.json"
BESS = json.loads(CASE.with_name("devices.json").read_text())["bess"][0]


class ControllerMessagesTest(unittest.TestCase):
    def test_one_step_flexibility(self):
        obs = sample()
        policy = NodeCostMPC(BESS)
        for soc, lo, hi in [(0.1, 0, 40), (0.11, -3.8, 40), (0.5, -40, 40), (0.99, -40, 4 / .95), (1, -40, 0)]:
            obs["components"]["bess"]["b1"]["soc_before_frac"] = soc
            status = policy.status(obs)
            self.assertAlmostEqual(status["available_cell_kwh"], (soc - .1) * 100)
            self.assertAlmostEqual(status["feasible_p_min_kw"], lo)
            self.assertAlmostEqual(status["feasible_p_max_kw"], hi)

    def test_mpc_windows(self):
        policy = NodeCostMPC(BESS)
        times = pd.date_range(sample()["timestamp"], periods=4, freq="15min")
        window = dict(start=times[1].isoformat(), steps=2, p_min_kw=-7, p_max_kw=10, id="a")
        policy.set_limits(window)
        policy.set_limits(window | dict(start=times[2], steps=1, p_max_kw=3, id="b"))
        self.assertEqual(policy.set_limits(window | dict(p_min_kw=1))["status"], "invalid")
        self.assertEqual(policy.status(sample(2))["limits_ids"], ["a", "b"])
        self.assertEqual(policy.status(sample(2))["feasible_p_max_kw"], 3)
        self.assertEqual(policy.status(sample(3))["limits_ids"], [])

        def solve(price):
            return plan(np.full(4, 60.), np.full(4, price), np.zeros(4), 60., BESS, .25, .17,
                        policy.config.degradation, policy.mpc.horizon_limits(times))

        np.testing.assert_allclose(solve(.01), [40, 10, 3, 40])
        np.testing.assert_allclose(solve(.6), [-40, -7, -7, -40])
        policy.set_limits(None)
        np.testing.assert_allclose(solve(.01), [40] * 4)

    def test_firm_window(self):
        """A commitment may exclude zero; when it conflicts with a C window, C wins."""
        mpc = NodeCostMPC(BESS).mpc
        start = mpc.case.timestamps[0]
        power = lambda: mpc.act([0], [.5], np.zeros((1, 96)))[0, :, 0].sum()
        self.assertEqual(mpc.set_limits(dict(start=start, steps=1, p_min_kw=10, p_max_kw=12, id="d"))["status"],
                         "invalid")
        self.assertEqual(mpc.set_limits(dict(start=start, steps=1, p_min_kw=10, p_max_kw=12, id="d"), firm=True)
                         ["status"], "applied")
        self.assertTrue(10 - 1e-6 <= power() <= 12 + 1e-6)
        mpc.set_limits(dict(start=start, steps=1, p_min_kw=-5, p_max_kw=5, id="c"))
        self.assertTrue(-5 - 1e-6 <= power() <= 5 + 1e-6)
        mpc.set_limits(None)
        self.assertEqual(mpc.limits_at(start)[2], ["d"])
        self.assertTrue(10 - 1e-6 <= power() <= 12 + 1e-6)

    def test_report_uses_executed_phases(self):
        policy = NodeCostMPC(BESS)
        for env in (MicrogridEnv(EnvironmentConfig(CASE, 2)), NamedEnvironment(TorchEnv(CASE))):
            self.addCleanup(env.close)
            obs, _ = env.reset()
            base = obs["base"]["s_base_kva"]
            command = PhaseAction(dict.fromkeys("abc", -2 / base), {"a": 1 / base, "b": 0., "c": -1 / base})
            for action, saturated in [(command, False), (TotalAction(60 / base), True)]:
                start = obs["timestamp"]
                obs, _, _, _, info = env.step(env.compose_actions(Action(bess={"b1": action})))
                report = policy.report(info, base_p_kw=-6 if not saturated else 60)
                self.assertEqual(report["start"], start)
                self.assertEqual(report["saturated"], saturated)
                self.assertAlmostEqual(sum(report["executed_p_kw"].values()), 40 if saturated else -6)
                self.assertAlmostEqual(report["executed_q_inj_kvar"]["c"], 0 if saturated else -1)
                self.assertEqual(report["soc_end_frac"], info["executed_action"]["bess"]["b1"]["soc_after_frac"])
                json.dumps(report)
            policy.set_limits(dict(start=start, steps=1, p_min_kw=-40, p_max_kw=10))
            self.assertAlmostEqual(policy.report(info)["violation_kw"], 30)
            policy.set_limits(None)

    def test_windows_come_before_the_loss_margin(self):
        """Below the margin the MPC recharges it; a window that forbids charging is kept instead."""
        for firm in (False, True):
            mpc = NodeCostMPC(BESS).mpc
            mpc.margin = .25
            power = lambda: mpc.act([0], [.1], np.full((1, 96), 20.))[0, :, 0].sum()
            self.assertAlmostEqual(power(), .25 / .95 / .25)
            mpc.set_limits(dict(start=mpc.case.timestamps[0], steps=4, p_min_kw=-5 * (not firm), p_max_kw=0, id="w"), firm=firm)
            self.assertAlmostEqual(power(), 0)

    def test_three_steps(self):
        """No message, a one-step window acknowledged and reported, then the expired window."""
        policy, env = NodeCostMPC(BESS), NamedEnvironment(TorchEnv(CASE))
        obs, _ = env.reset()
        window = dict(id="c1", start=pd.Timestamp(obs["timestamp"]) + pd.Timedelta(minutes=15), steps=1, p_min_kw=-5, p_max_kw=0)
        self.assertEqual(policy.set_limits(window, now=obs["timestamp"])["status"], "scheduled")
        soc, base = None, obs["base"]["s_base_kva"]
        for ids, request, executed in [([], 20, 20), (["c1"], 0, 0), ([], 60, 40)]:
            status = policy.status(env.observe_controller(BESS["bus"], {"bess": ["b1"]}))
            if soc is not None:
                self.assertEqual(status["soc_frac"], soc)  # continuous SoC across steps
            self.assertEqual(status["limits_ids"], ids)
            self.assertEqual(status["feasible_p_max_kw"], 0 if ids else 40)  # the window caps charging
            obs, _, _, _, info = env.step(env.compose_actions(Action(bess={"b1": TotalAction(request / base)})))
            report = policy.report(info)
            self.assertEqual((report["limits_ids"], report["violation_kw"], report["saturated"]), (ids, 0., request > 40))
            self.assertAlmostEqual(sum(report["executed_p_kw"].values()), executed)
            soc = report["soc_end_frac"]
        self.assertEqual(policy.set_limits(window, now=obs["timestamp"])["status"], "expired")
