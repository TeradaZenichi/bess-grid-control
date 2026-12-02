from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from tools.build_pv_profile import SOURCE, build_profile


CASE = Path(__file__).resolve().parents[1] / "data/switzerland/5bus/config.json"


class FixedPVTest(unittest.TestCase):
    def test_profile_matches_demand_and_interpolates_leap_day(self):
        timestamps = pd.read_csv(CASE.parent / "unbalanced_demand.csv", usecols=["timestamp"]).timestamp
        frame = pd.read_csv(CASE.parent / "pv.csv")
        self.assertEqual(len(frame), 70176)
        pd.testing.assert_series_equal(frame.timestamp, timestamps)
        self.assertTrue(frame.pv1_kw.between(0, 200).all())
        expected = build_profile(pd.read_csv(SOURCE), timestamps, 200)
        np.testing.assert_allclose(frame.pv1_kw, expected, rtol=0, atol=1e-12)
        values = frame.set_index(pd.to_datetime(frame.timestamp, utc=True)).pv1_kw
        np.testing.assert_allclose(values.loc["2024-02-29"],
                                   (values.loc["2023-02-28"].to_numpy() + values.loc["2023-03-01"].to_numpy()) / 2,
                                   rtol=0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
