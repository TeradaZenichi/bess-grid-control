"""Forecasts and load estimates use only what is known when deciding (no wrap-around, no own realization at t = 0)."""
import unittest

import numpy as np

from controllers.mpc import grid, replay


DAY = 96
YEAR = 4 * DAY  # a short "year": the training steps lie in the first one, the test steps in the second


def series(seed=0):
    rng = np.random.default_rng(seed)
    load, measured = rng.normal(20, 5, 2 * YEAR), rng.normal(20, 5, 2 * YEAR)
    return load, measured, rng.normal(size=(2 * YEAR, 3))


class LoadEstimateTest(unittest.TestCase):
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
        measured, last = signal(100.0), signal(0.0)
        x = estimator.features(measured, last, np.arange(6))
        lags = {lag: 9 + 1 + i * 9 for i, lag in enumerate(grid.EDGE_LAGS)}  # 9 edge values, calendar, then each lag
        for lag, column in lags.items():
            np.testing.assert_array_equal(x[lag:, column], last["magnitude"][:-lag, 0])
            np.testing.assert_array_equal(x[:lag, column], measured["magnitude"][0, 0])  # before the series: measured


if __name__ == "__main__":
    unittest.main()
