import json
import unittest

from opendss_environment import Action, EnvironmentConfig, MicrogridEnv, PhaseAction, TotalAction
from powerflow_torch_environment import MicrogridEnv as TorchEnv, NamedEnvironment

from controllers.base import ROOT
from controllers.mpc.node_cost import NodeCostMPC
from controllers.sac.controller import SACController
from tests.test_sac_observation import SCALING, sample


CASE = ROOT / "data/switzerland/5bus_v3/config.json"
BESS = json.loads(CASE.with_name("devices.json").read_text())["bess"][0]


class ControllerMessagesTest(unittest.TestCase):
    def test_one_step_flexibility(self):
        obs = sample()
        for policy in (NodeCostMPC(BESS), SACController(BESS, scaling=SCALING)):
            for soc, lo, hi in [(0.1, 0, 40), (0.11, -3.8, 40), (0.5, -40, 40), (0.99, -40, 4 / .95), (1, -40, 0)]:
                obs["components"]["bess"]["b1"]["soc_before_frac"] = soc
                status = policy.status(obs)
                self.assertAlmostEqual(status["available_cell_kwh"], (soc - .1) * 100)
                self.assertAlmostEqual(status["feasible_p_min_kw"], lo)
                self.assertAlmostEqual(status["feasible_p_max_kw"], hi)
            with self.assertRaises(NotImplementedError):
                policy.set_limits({"p_max_kw": 10})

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
