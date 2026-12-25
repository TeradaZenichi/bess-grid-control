"""Local MPC calibration and dispatch must not read hidden signals."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from controllers import mpc
from controllers.base import shared_case
from controllers.episodes import split_episodes
from controllers.mpc import grid
from controllers.objectives import COMBINATIONS
from tools.compare_grid import policy


class LocalMPCTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        config = mpc.Config()
        cls.case = shared_case(config.case_path)
        cls.bess = next(b.config for b in cls.case.bess if b.id == config.bess_id)
        cls.view = grid.GridView(cls.case, cls.bess)
        cls.hidden = sorted(set(range(len(cls.case.network.nodes))) - set(cls.view.nodes))
        cls.settings = config.grid
        cls.model = grid.sensitivities(cls.case, cls.bess, cls.view, cls.settings)

    def test_calibration_only_reads_training_busbar_and_meter(self):
        train = split_episodes(self.case)[0]
        allowed = {t for w in train for t in range(w["start_step"], w["end_step_exclusive"])}
        reset, signals = grid.MicrogridEnv.reset, self.view.signals
        sampled = set()

        def record(env, **kwargs):
            sampled.update(kwargs["start_step"])
            return reset(env, **kwargs)

        def hide(voltage, branches):
            voltage[:, self.hidden] = torch.nan
            for value in (branches.power_kva, branches.current_amps):
                value[:, :self.view.meter] = torch.nan
                value[:, self.view.meter + 1:] = torch.nan
            return signals(voltage, branches)

        with patch.object(grid.MicrogridEnv, "reset", record), patch.object(self.view, "signals", hide):
            masked = grid.sensitivities(self.case, self.bess, self.view, self.settings)
        self.assertEqual(len(sampled), self.settings["sensitivity_samples"])
        self.assertTrue(sampled <= allowed)
        for name, shape in (("magnitude", (3, 6)), ("negative", (1, 2, 6)), ("current", (3, 2, 6))):
            self.assertEqual(masked[name].shape, shape)
            self.assertTrue(np.isfinite(masked[name]).all())
            np.testing.assert_allclose(masked[name], self.model[name])

    def test_forecast_does_not_cross_windows_or_lanes(self):
        with patch.object(grid, "sensitivities", return_value=self.model):
            agent = grid.LocalMPC(self.case, self.bess, {"voltage": 1000})
        edge = np.ones((2, 3)), np.zeros((2, 1, 2)), np.zeros((2, 3, 2))
        with patch.object(grid, "plan", side_effect=lambda idle, *args: idle["magnitude"]) as solve:
            for t in range(96):
                edge[0][:] = [[.94] * 3, [1.06] * 3]
                agent.act([t, t], [.5, .5], np.ones((2, 96)), edge, np.zeros((2, 3, 2)))
            np.testing.assert_allclose(solve.call_args_list[-2].args[0]["magnitude"], .94)
            np.testing.assert_allclose(solve.call_args_list[-1].args[0]["magnitude"], 1.06)
            edge[0][:] = 1.
            result = agent.act([500, 500], [.5, .5], np.ones((2, 96)), edge, np.zeros((2, 3, 2)))
            np.testing.assert_allclose(result, 1.)

    def test_all_objectives_ignore_hidden_voltages(self):
        env = grid.MicrogridEnv(self.case, num_envs=2, device="cpu", dtype=torch.float64)
        env.select_observation_branches([self.view.meter])
        obs, _ = env.reset(start_step=[2470, 2470], episode_steps=[2, 2])
        obs.voltage_pu[1, self.hidden] = torch.nan
        m = dict(obs=obs, index=obs.index.numpy(), soc=np.full(2, .5),
                 forecast=np.full((2, 96), 30.), previous=np.zeros((2, 3, 2)))
        with patch.object(grid, "sensitivities", return_value=self.model), patch.object(grid, "node_load", side_effect=AssertionError):
            for terms in COMBINATIONS:
                name = "mpc" if terms == ("economic",) else "mpc_" + "_".join(terms)
                with self.subTest(name):
                    command = policy(name, self.case, self.bess, None)(m)
                    self.assertEqual(command.shape, (2, 3, 2))
                    self.assertTrue(np.isfinite(command).all())
                    np.testing.assert_allclose(command[0], command[1], atol=1e-8)
