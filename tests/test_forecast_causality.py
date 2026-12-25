"""Forecasts and load estimates use only what is known when deciding (no wrap-around, no own realization at t = 0)."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from controllers.residual_sac import trainer
from controllers.base import Config
from controllers.episodes import split_episodes
from controllers.common.observation import calendar_features
from controllers.common.torch_collection import stack_states

from controllers.edge_mpc import grid
from controllers.common import demand as replay


DAY = 96
YEAR = 4 * DAY  # a short "year": the training steps lie in the first one, the test steps in the second


def series(seed=0):
    rng = np.random.default_rng(seed)
    load, measured = rng.normal(20, 5, 2 * YEAR), rng.normal(20, 5, 2 * YEAR)
    return load, measured, rng.normal(size=(2 * YEAR, 3))


class LoadEstimateTest(unittest.TestCase):
    def test_validation_and_test_meter_readings_do_not_change_fit(self):
        agent = trainer()
        case, bess = agent.case, agent.case.bess[0].config
        train, _ = split_episodes(case)
        calendar = calendar_features(case.timestamps, agent.config.observation_timezone)
        series = replay.meter_series(case, bess)
        load, measured = series["post"], series["pre"]
        expected = replay.fit_load(load, measured, calendar, train, DAY)
        hidden = np.ones(len(load), dtype=bool)
        for w in train:
            hidden[w["start_step"]:w["end_step_exclusive"]] = False
        load[hidden], measured[hidden] = np.nan, np.nan
        np.testing.assert_array_equal(replay.fit_load(load, measured, calendar, train, DAY), expected)
        with patch.object(replay, "meter_series", return_value=series):
            demand = replay.MeterForecast(case, bess, vars(Config.controller("mpc")), 2)
            index = np.flatnonzero(hidden)[[0, -1]]
            prediction = demand.predict([0, 1], index, [2., 8.])
            self.assertTrue(np.isfinite(prediction).all())
            np.testing.assert_array_equal(prediction[:, 1], [2., 8.])

    def test_same_time_independent_histories_and_partial_reset(self):
        case = trainer().case
        demand = replay.MeterForecast(case, case.bess[0].config, vars(Config.controller("mpc")), 2)
        demand.predict([0, 1], [10, 10], [4., 4.])
        demand.record([0, 1], np.array([45., -8.]), np.array([40., -1.]))
        forecast = demand.predict([0, 1], [11, 11], [4., 4.])
        np.testing.assert_array_equal(forecast[:, 1], [5., -7.])
        reset = demand.predict([0], [11], [3.], clear=True)
        self.assertEqual(reset[0, 1], 3.)
        self.assertEqual(list(demand.history[1]), [-7.])

    def test_no_future_or_out_of_window_samples_in_similar_days(self):
        history = np.arange(2 * DAY, dtype=float)
        days = np.full(DAY, 2)  # Wednesday follows two weekdays.
        expected = (history[:DAY] + history[DAY:]) / 2
        np.testing.assert_array_equal(replay.forecast(history, days, "similar_days"), expected)
        days.fill(0)  # Monday follows a weekend.
        np.testing.assert_array_equal(replay.forecast(history, days, "similar_days"), np.full(DAY, history[-1]))

    def test_lags_do_not_wrap_and_start_from_the_first_measurement(self):
        load, measured, calendar = series()
        x = replay.load_features(load, measured, calendar, DAY)
        columns = {1: 2, 2: 3, 4: 4, DAY: 5}  # load lag -> feature column
        np.testing.assert_array_equal(x[:, 0], measured)
        np.testing.assert_array_equal(x[1:, 1], measured[:-1])
        self.assertEqual(x[0, 1], measured[0])
        for lag, column in columns.items():
            np.testing.assert_array_equal(x[lag:, column], load[:-lag])
            np.testing.assert_array_equal(x[:lag, column], measured[0])  # t = 0: the pre-action measurement
            self.assertEqual(x[YEAR, column], load[YEAR - lag])  # the year turn keeps the past

    def test_the_test_year_does_not_change_the_training_fit(self):
        load, measured, calendar = series()
        train = np.arange(DAY, YEAR - DAY)

        def coefficients(load, measured):
            x = replay.load_features(load, measured, calendar, DAY)
            return np.linalg.lstsq(x[train], load[train], rcond=None)[0]

        changed_load, changed_measured = load.copy(), measured.copy()
        changed_load[YEAR:] += 100.0
        changed_measured[YEAR:] -= 50.0
        np.testing.assert_array_equal(coefficients(load, measured), coefficients(changed_load, changed_measured))

    def test_future_realizations_do_not_change_past_estimates(self):
        load, measured, calendar = series()
        coefficients = np.random.default_rng(1).normal(size=replay.load_features(load, measured, calendar, DAY).shape[1])
        before = replay.load_features(load, measured, calendar, DAY) @ coefficients
        for k in (0, 1, 2, 4, DAY, YEAR):
            changed_load, changed_measured = load.copy(), measured.copy()
            changed_load[k] += 10.0  # the load over step k is known only after it
            changed_measured[k + 1] += 10.0  # the measurement at the start of step k + 1
            after = replay.load_features(changed_load, changed_measured, calendar, DAY) @ coefficients
            np.testing.assert_array_equal(after[:k + 1], before[:k + 1])


class HistoryTest(unittest.TestCase):
    def test_past_excludes_the_current_step(self):
        values = np.arange(10.0)
        np.testing.assert_array_equal(replay.past(values, 5, 3, -1.0), [2.0, 3.0, 4.0])
        np.testing.assert_array_equal(replay.past(values, 0, 3, -1.0), [-1.0])  # t = 0: the pre-action measurement
        signals = np.arange(20.0).reshape(10, 2)
        np.testing.assert_array_equal(replay.past(signals, 0, 3, signals[0] - 1), [[-1.0, 0.0]])

    def test_edge_estimator_features_are_causal(self):
        estimator = object.__new__(grid.EdgeEstimator)
        estimator.busbar, estimator.calendar = [0], np.zeros((6, 1))
        signal = lambda offset: {"magnitude": np.arange(6.0)[:, None] + offset, "negative": np.zeros((6, 1, 2)),
                                 "current": np.zeros((6, 3, 2))}
        measured = signal(100.0)
        steps = np.arange(2, 6)
        x = estimator.features(measured, steps, 2)
        for i, lag in enumerate(grid.EDGE_LAGS):
            np.testing.assert_array_equal(x[:, 10 + i * 9], measured["magnitude"][np.maximum(steps - lag, 2), 0])

    def test_edge_forecast_ignores_initial_interior_and_other_windows(self):
        edge = object.__new__(grid.EdgeMPC)
        edge.case = type("Case", (), {"dt_h": .25})
        edge.settings = dict(horizon_hours=24, history_days=28, forecast="similar_days", forecast_days=6)
        edge.perfect, edge.weekdays = False, np.zeros(210, dtype=int)
        edge.start = np.arange(210)
        edge.prices = np.ones((210, 2))
        edge.first = {"load": 1.0, "magnitude": np.array([9.])}
        edge.idle = {"magnitude": np.full((210, 1), 9.)}
        for t in (0, 100):
            edge.idle["magnitude"][t] = 1.02
            np.testing.assert_allclose(edge.forecasts(t, np.ones(96))["magnitude"], 1.02)

    @torch.no_grad()
    def test_local_signals_and_residual_ignore_hidden_buses_and_global_angle(self):
        agent = trainer()
        _, _, scopes = agent.prepare()
        c = agent.COLLECTOR(agent, 2, scopes)
        obs, _ = c.env.reset(start_step=[0, 0], episode_steps=[2, 2])
        view = grid.GridView(agent.case, agent.bess)
        hidden = [i for i in view.nodes if i not in view.phases[0]]
        obs.voltage_pu[1, hidden] += 1.
        for values in (obs.voltage_pu, obs.branches.current_amps):
            values[1] = torch.stack((-values[1, ..., 1], values[1, ..., 0]), dim=-1)
        for signal in view.signals(obs.voltage_pu, obs.branches, local=True):
            np.testing.assert_allclose(signal[0], signal[1], atol=1e-12)
        c.encode(obs, obs.active)
        torch.testing.assert_close(c.history[0], c.history[1])
        action = agent.actor.deterministic_action(stack_states(c._states([0, 1]).values()))
        command = c.dispatch(torch.arange(2), action, obs)
        torch.testing.assert_close(command[0], command[1])


if __name__ == "__main__":
    unittest.main()
