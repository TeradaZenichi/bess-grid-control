from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from opendss_environment.elements import BESS as DSSBESS, BESSConfig
from powerflow_torch_environment import MicrogridEnv, TensorAction, elements

from controllers.base import shared_case
from controllers import rules
from controllers.edge_mpc import grid as edge_grid
from controllers.mpc import grid
from controllers.objectives import COMBINATIONS
from tools.compare_grid import policy


ROOT = Path(__file__).resolve().parents[1]

BESS = {"s_max_kva": 50.0, "p_charge_max_kw": 40.0, "p_discharge_max_kw": 40.0, "e_cap_kwh": 100.0,
        "eta_charge": 0.95, "eta_discharge": 0.95, "soc_min_frac": 0.1, "soc_max_frac": 1.0, "q_loss_rated_kw": 0.5}
SETTINGS = {"degradation": {"cycle_cost": 0.025, "calendar_cost": 0.00089, "calendar_soc": 0.5},
            "terminal_price": 0.17}
LIMITS = {"v_min_pu": 0.95, "v_max_pu": 1.05, "vuf_max_pct": 2.0}


class RulesTest(unittest.TestCase):
    def test_volt_var_watt_follows_each_phase(self):
        p, q = rules.volt_var_watt(np.array([[0.93, 1.0, 1.07]]), BESS)[0].T
        self.assertTrue(p[0] < 0 < p[2] and p[1] == 0)  # discharge at low, charge at high voltage
        self.assertTrue(q[0] > 0 > q[2] and q[1] == 0)  # inject at low, absorb at high voltage
        self.assertTrue((np.hypot(p, q) <= BESS["s_max_kva"] / 3 + 1e-9).all())

    def test_phase_balance_is_energy_neutral_and_equalizes(self):
        load = np.array([[[10.0, 2.0], [4.0, 1.0], [1.0, 0.0]]])
        p, q = rules.phase_balance(load, np.array([0.5]), BESS)[0].T
        self.assertAlmostEqual(p.sum(), 0), self.assertAlmostEqual(q.sum(), 0)
        np.testing.assert_allclose(load[0, :, 0] + p, 5.0), np.testing.assert_allclose(load[0, :, 1] - q, 1.0)

    def test_peak_shaving_discharges_above_and_recharges_below(self):
        p = rules.peak_shaving(np.array([120.0, 80.0, 20.0]), 130.0, BESS)[:, :, 0].sum(axis=1)
        np.testing.assert_allclose(p, [-16.0, 0.0, 40.0])


class PhaseTransferTest(unittest.TestCase):
    def test_power_moved_between_phases_pays_only_the_inverter(self):
        case = shared_case(ROOT / "data/switzerland/5bus_v3/config.json")
        bess = case.bess[0].config
        env = MicrogridEnv(case, num_envs=1, device="cpu", dtype=torch.float64,
                           controllers={"b": {"devices": {"bess": ["b1"]}, "weights": {"throughput": 1.0}}})
        env.reset(start_step=[1000], episode_steps=[1])
        dispatch = env.zero_bess.clone()
        dispatch[0, 0, :, 0] = torch.tensor([10.0, -5.0, -5.0]) / env.base_kva  # net zero
        obs, _, _, _, info = env.step(TensorAction(bess=dispatch), full_info=True)
        loss = 2 * (1 - bess["inverter_efficiency"]) * 10.0  # kW, two conversions of the 10 kW moved
        self.assertAlmostEqual(float(obs.bess_soc[0, 0]), 0.5 - loss * case.dt_h / bess["e_cap_kwh"], places=9)
        self.assertAlmostEqual(-float(info["rewards"]["terms"]["b"]["throughput"][0]), loss * case.dt_h, places=6)

    def test_torch_and_opendss_batteries_agree_and_conserve_energy(self):
        """Random per-phase commands at random SoC (fixed seed): same execution in both models, balance below 1e-8 kWh."""
        config = shared_case(ROOT / "data/switzerland/5bus_v3/config.json").bess[0].config
        torch_bess = elements.BESS([config], [[True] * 3], device="cpu", dtype=torch.float64)
        rng, dt = np.random.default_rng(0), 0.25
        socs = np.concatenate(([0.1, 0.1, 1.0, 1.0], rng.uniform(0.1, 1.0, 196)))
        p_request = rng.uniform(-25, 25, (200, 3))
        q_request = rng.uniform(-20, 20, (200, 3)) * (rng.random((200, 1)) < 0.5)
        p_request[:4] = [[10.2, -10.0, 0.0], [12.0, -11.0, 0.5], [-10.0, 10.2, 0.0], [20.0, -5.0, -5.0]]  # at the SoC limits
        point = torch_bess.operate(torch.tensor(socs), torch.tensor(p_request), torch.tensor(q_request), dt)
        p, loss, soc = point.active_kw.numpy(), point.inverter_loss_kw.numpy(), point.soc.numpy()
        net = p.sum(axis=1)
        stored = (config["eta_charge"] * net.clip(0) - (-net).clip(0) / config["eta_discharge"] - loss) * dt
        np.testing.assert_array_less(np.abs((soc - socs) * config["e_cap_kwh"] - stored), 1e-8)
        self.assertTrue(((soc >= config["soc_min_frac"]) & (soc <= config["soc_max_frac"])).all())
        np.testing.assert_array_less(np.hypot(p, point.reactive_kvar.numpy()), config["s_max_kva"] / 3 + 1e-9)
        fields = {name: config[name] for name in BESSConfig.__dataclass_fields__ if name in config}
        for lane in range(len(socs)):
            bess = DSSBESS(BESSConfig(**fields | {"phases": tuple(config["phases"]), "soc_init_frac": float(socs[lane])}))
            dss_p, dss_q = bess.operate_phases(dict(zip("abc", p_request[lane])), dict(zip("abc", q_request[lane])), dt)
            np.testing.assert_allclose(list(dss_p.values()), p[lane], atol=1e-9)
            np.testing.assert_allclose(list(dss_q.values()), point.reactive_kvar[lane].numpy(), atol=1e-9)
            self.assertAlmostEqual(bess.soc, soc[lane], places=12)


class GridPlanTest(unittest.TestCase):
    def setUp(self):
        n, self.n = 8, 8
        rng = np.random.default_rng(0)
        self.model = {"magnitude": np.c_[np.full((3, 3), -8e-4), np.full((3, 3), 1.8e-3)],
                      "negative": rng.normal(0, 0.07, (2, 2, 6)), "current": rng.normal(0, 0.02, (3, 2, 6))}
        self.idle = {"load": np.full(n, 20.0), "magnitude": np.full((n, 3), 1.0),
                     "negative": np.zeros((n, 2, 2)), "current": np.zeros((n, 3, 2))}
        self.prices = np.full(n, 0.2), np.full(n, 0.1)

    def solve(self, weights, **idle):
        return grid.plan(self.idle | idle, *self.prices, 50.0, BESS, 0.25, SETTINGS, self.model, weights, LIMITS, cache={})

    def test_mpc_matrix(self):
        case = shared_case(ROOT / "data/switzerland/5bus_v3/config.json")
        self.prices[0][0] = .8
        with patch.object(grid, "LocalMPC") as local, patch.object(edge_grid, "EdgeMPC") as edge:
            policy("mpc_economic", case, case.bess[0].config, None)
            policy("edge_mpc_economic", case, case.bess[0].config, None)
            local.assert_not_called()
            edge.assert_not_called()
            for terms in COMBINATIONS:
                code = "_".join(terms)
                if code == "economic":
                    continue
                with self.subTest(code=code):
                    policy("mpc_" + code, case, case.bess[0].config, None)
                    policy("edge_mpc_" + code, case, case.bess[0].config, None)
                    weights = edge.call_args.args[2]
                    self.assertEqual(local.call_args.args[2], weights)
                    self.assertEqual(set(weights), set(terms) | {"economic"})
                    p, q = self.solve(weights).T
                    if "economic" in terms:
                        self.assertLess(p.sum(), -1.)
                    else:
                        np.testing.assert_allclose([p, q], 0., atol=1e-6)

    def test_without_grid_terms_the_phases_stay_balanced(self):
        p, q = self.solve({}).T
        np.testing.assert_allclose(p, p[0], atol=1e-6), np.testing.assert_allclose(q, 0, atol=1e-6)

    def test_undervoltage_is_relieved_within_the_rating(self):
        command = self.solve({"voltage": 1000.0}, magnitude=np.full((self.n, 3), 0.94))
        predicted = 0.94 + self.model["magnitude"] @ command.T.ravel()
        self.assertTrue((predicted >= 0.95 - 1e-6).all())
        self.assertTrue((np.hypot(*command.T) <= BESS["s_max_kva"] / 3 + 1e-6).all())

    def test_unbalance_is_reduced(self):
        negative = np.zeros((self.n, 2, 2))
        negative[..., 0] = 3.0  # 3 % VUF at both buses
        command = self.solve({"unbalance": 100.0}, negative=negative)
        after = negative[0] + self.model["negative"] @ command.T.ravel()
        self.assertLess(np.hypot(*after.T).max(), 2.0 + 1e-6)


if __name__ == "__main__":
    unittest.main()
