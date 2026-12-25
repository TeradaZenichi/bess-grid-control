"""controllers.objectives: Torch terms against raw diagnostics, numpy penalties against Torch terms, trainer scopes.

Window: 26 Jan 2023, 16:30-20:00 UTC, with T4 overload, voltage and VUF excess under a per-phase dispatch.
"""
from collections import namedtuple
from pathlib import Path
import unittest

import numpy as np
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from controllers.base import Config, shared_case
from controllers.edge_mpc.grid import GridView
from controllers.common.demand import meter_reward
from controllers import ppo, residual_ppo, residual_sac, residual_td3, sac, td3
from controllers.objectives import COMBINATIONS, TERMS as ALL_OBJECTIVES, Objectives
from controllers.residual_sac import trainer as residual_trainer
from controllers.sac import trainer


ROOT = Path(__file__).resolve().parents[1]
CASE = shared_case(ROOT / "data/switzerland/5bus_v3/config.json")
BESS = CASE.bess[0].config
VIEW = GridView(CASE, BESS)
OBJECTIVES = Objectives(Config.controller("mpc"), CASE, BESS)
DT, START, STEPS = CASE.dt_h, 2470, 14
TERMS = ("node_cost", "voltage", "unbalance", "branch_overload")
Step = namedtuple("Step", "terms diagnostics meter_reward import_kw buy sell voltage")


def run():
    """Per-step terms of OBJECTIVES.scope and the raw signals of the node under a fixed per-phase command."""
    env = MicrogridEnv(CASE, num_envs=1, device="cpu", dtype=torch.float64,
                       controllers={"node": OBJECTIVES.scope(dict.fromkeys(TERMS, 1.0))})
    env.select_observation_branches([VIEW.meter])
    obs, _ = env.reset(start_step=[START], episode_steps=[STEPS])
    steps = []
    for k in range(STEPS):
        command = np.zeros((3, 2))
        command[:, 0] = 12 * np.sin(k / 7 + np.arange(3) * 2.1) - 8 * np.cos(k / 11)  # net power and transfers
        command[:, 1] = 6 * np.cos(k / 5 + np.arange(3))
        action = env.zero_bess.clone()
        action[0, VIEW.target] = torch.as_tensor(command) / env.base_kva
        rates = obs.rates
        obs, _, _, _, info = env.step(TensorAction(bess=action), full_info=True)
        power = -info["branches"].power_kva[:, VIEW.meter, VIEW.columns, 0].sum(1)
        steps.append(Step({term: float(value[0]) for term, value in info["rewards"]["terms"]["node"].items()},
                          info["diagnostics"], float(meter_reward(power, rates, DT)[0]), float(power[0]),
                          *rates[0].tolist(), torch.view_as_complex(info["executed_voltage_pu"][0]).numpy()))
    return steps, [env.sim.diagnostics.three_phase_buses.index(bus) for bus in OBJECTIVES.buses]


class ObjectiveTermsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.steps, cls.vuf_buses = run()

    def check(self, term, values):
        expected = [-s.terms[term] * (DT if term != "node_cost" else 1) for s in self.steps]
        self.assertGreater(sum(map(abs, expected)), 0)
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)

    def test_torch_terms_are_the_diagnostics_at_the_node_and_the_t4_meter(self):
        self.check("voltage", [float(s.diagnostics["voltage_excess_pu"][0, VIEW.nodes].sum()) * DT for s in self.steps])
        self.check("unbalance", [float((s.diagnostics["vuf_pct"][0, self.vuf_buses] - 2.0).clip(0).sum()) * DT
                                 for s in self.steps])
        self.check("node_cost", [-s.meter_reward for s in self.steps])
        loading = [s.diagnostics["branch_loading_frac"][0, VIEW.meter, VIEW.columns].numpy() for s in self.steps]
        self.check("branch_overload", [float((value - 1).clip(0).sum()) * DT for value in loading])

    def test_numpy_penalties_reproduce_the_torch_terms(self):
        phases = [[CASE.network.nodes.index(f"{bus}.{p}") for p in (1, 2, 3)] for bus in OBJECTIVES.buses]
        self.check("voltage", [OBJECTIVES.voltage_excess(np.abs(s.voltage[VIEW.nodes])) for s in self.steps])
        self.check("unbalance", [OBJECTIVES.vuf_excess(s.voltage[phases]) for s in self.steps])
        self.check("node_cost", [OBJECTIVES.bill(s.import_kw, s.buy, s.sell) for s in self.steps])
        self.check("branch_overload", [OBJECTIVES.overload_excess(
            s.diagnostics["branch_loading_frac"][0, VIEW.meter, VIEW.columns].numpy()) for s in self.steps])


class TrainerScopesTest(unittest.TestCase):
    def test_trainers_keep_the_weights_and_limits_they_had_before_objectives(self):
        wear = {"throughput": 0.025 / 2, "soc_reserve": 0.00089 * BESS["e_cap_kwh"] * DT}
        residual = {"unbalance": 100 * DT} | wear
        expected = {"node_cost": {"node_cost": 1.0} | wear, "economic_unbalance": {"node_cost": 1.0} | residual,
                    "residual": residual, "fixed": residual | {"voltage": 1000 * DT},
                    "cmdp": residual | {"voltage": 1000 * DT},
                    "all": {"node_cost": 1.0} | residual | {"voltage": 1000 * DT, "branch_overload": 1000 * DT}}
        agents = {"node_cost": trainer(), "economic_unbalance": trainer({"objectives": ("economic", "unbalance")}),
                  "all": trainer({"objectives": ALL_OBJECTIVES})}
        agents["residual"] = residual_trainer({"objectives": ("economic", "unbalance")})
        agents |= {name: residual_trainer({"variant": name, "objectives": ALL_OBJECTIVES[:3]}) for name in ("fixed", "cmdp")}
        for name, agent in agents.items():
            with self.subTest(name):
                scope = agent.prepare()[2][BESS["id"]]
                self.assertEqual(scope["weights"].keys(), expected[name].keys())
                for term, weight in expected[name].items():
                    self.assertAlmostEqual(scope["weights"][term], weight, places=12)
                self.assertEqual(scope["buses"], OBJECTIVES.buses)
                self.assertEqual(scope["parameters"]["soc_reserve"], {"maximum": 0.5})
                if "node_cost" in expected[name]:
                    self.assertEqual(scope["parameters"]["node_cost"], {"meter": "Transformer.t4", "terminal": 2})
                if "unbalance" in expected[name]:
                    self.assertEqual(scope["parameters"]["unbalance"], {"maximum_pct": 2.0})
                if "voltage" in expected[name]:
                    self.assertEqual(scope["parameters"]["voltage"], {"v_min": 0.95, "v_max": 1.05})
                if "branch_overload" in expected[name]:
                    self.assertEqual((scope["branches"], scope["parameters"]["branch_overload"]),
                                     (["Transformer.t4"], {"terminal": 2}))

    def test_direct_matrix(self):
        self.assertEqual(len(COMBINATIONS), 15)
        for selected in COMBINATIONS:
            self.assertIsInstance(selected, tuple)
            expected = OBJECTIVES.economic() if "economic" in selected else {}
            for key, term, weight in zip(("voltage", "unbalance", "overload"), TERMS[1:], (1000., 100., 1000.)):
                if key in selected:
                    expected[term] = weight
            for package in (sac, td3, ppo):
                with self.subTest(objectives=selected, algorithm=package.__name__):
                    agent = package.trainer({"objectives": selected, "cpu_threads": 1})
                    _, size, scopes = agent.prepare()
                    self.assertEqual(size, 1 if selected == ("economic",) else 6)
                    self.assertEqual(scopes[BESS["id"]]["weights"], OBJECTIVES.scope(expected)["weights"])
                    if "economic" not in selected:
                        self.assertEqual(agent.settlement(.1, .2, .05), 0.)
                        self.assertEqual(agent.reward(None, -25., None, None, None), -1.)

    def test_residual_matrix(self):
        for package in (residual_sac, residual_td3, residual_ppo):
            config = package.Config()
            self.assertEqual((config.variant, config.objectives), ("fixed", ALL_OBJECTIVES))
            for selected in COMBINATIONS:
                if "economic" in selected and len(selected) > 1:
                    with self.subTest(objectives=selected, algorithm=package.__name__):
                        agent = package.trainer({"objectives": selected, "cpu_threads": 1})
                        _, size, scopes = agent.prepare()
                        expected = OBJECTIVES.select(selected[1:]) | OBJECTIVES.wear()
                        self.assertEqual(size, 5)
                        self.assertEqual(scopes[BESS["id"]], OBJECTIVES.scope(expected))
            with self.assertRaisesRegex(ValueError, "voltage"):
                package.trainer({"variant": "cmdp", "objectives": ("economic", "overload")})

    def test_default_trial_names(self):
        """The residual variants share one results folder: the variant leads the trial name."""
        self.assertTrue(trainer({"objectives": ALL_OBJECTIVES}).run_name().startswith("trial_"))
        for name in ("fixed", "cmdp"):
            self.assertTrue(residual_trainer({"variant": name}).run_name().startswith(f"{name}_trial_"))


if __name__ == "__main__":
    unittest.main()
