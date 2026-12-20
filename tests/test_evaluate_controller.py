import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from controllers.base import Config
from controllers.mpc.tools.named import NodeCostMPC
from tools.verification.evaluate_controller import evaluate, torch_commands, year_windows


class ControllerEvaluationTest(unittest.TestCase):
    def test_local_year_windows_include_leap_year_and_have_no_overlap(self):
        config = Config.controller()
        self.assertEqual(year_windows(config), [
            ("train_eval", 2023, 0, 35040, 35040),
            ("test", 2024, 35040, 35136, 35136),
        ])
        config.evaluation["step_limit"] = 4
        self.assertEqual(year_windows(config, groups=("test",)), [("test", 2024, 35040, 4, 35136)])

    def test_evaluation_calls_controller_and_saves_separate_period_results(self):
        with TemporaryDirectory() as directory:
            with patch.object(NodeCostMPC, "act", autospec=True, side_effect=NodeCostMPC.act) as act:
                frame = evaluate({"output_root": directory, "step_limit": 4})
                self.assertEqual(act.call_count, 8)
            self.assertEqual(frame.group.tolist(), ["train_eval", "test"])
            self.assertEqual(frame.steps.tolist(), [4, 4])
            self.assertFalse(frame.complete_year.any())
            reports = list(Path(directory).rglob("evaluation.json"))
            self.assertEqual(len(reports), 2)
            for report in reports:
                metadata = json.loads(report.read_text())
                folder = report.parent
                year = metadata["metrics"]["year"]
                buses = pd.read_csv(folder / "sim_buses_timeseries.csv.gz")
                devices = pd.read_csv(folder / "sim_devices_timeseries.csv.gz")
                nodes = pd.read_csv(folder / "node_costs.csv.gz")
                branches = pd.read_csv(folder / "branches.csv.gz")
                self.assertTrue(metadata["reset_each_year"])
                self.assertEqual(metadata["policy_status"], "mpc")
                self.assertEqual(len(buses), 4)
                pd.testing.assert_series_equal(buses.timestamp, devices.timestamp)
                pd.testing.assert_series_equal(buses.timestamp, nodes.timestamp)
                local_start = pd.Timestamp(buses.timestamp.iloc[0]).tz_convert("Europe/Zurich")
                self.assertEqual(local_start, pd.Timestamp(f"{year}-01-01", tz="Europe/Zurich"))
                self.assertAlmostEqual(buses.grid_cost.sum(), metadata["metrics"]["feeder_cost"])
                self.assertAlmostEqual(nodes.b1.sum(), metadata["metrics"]["node_cost_b1"])
                mpc = act.call_args_list[0 if year == 2023 else 4].args[0]
                meter = branches[(branches.element.str.lower() == "transformer.t4") & (branches.terminal == 2)]
                power = -meter.groupby("timestamp", sort=False).p_flow_pu.sum().to_numpy() * mpc.scaling.s_base_kva
                rates = mpc.mpc.prices[mpc.steps[pd.to_datetime(nodes.timestamp, utc=True)].to_numpy()]
                np.testing.assert_allclose(nodes.b1, power * np.where(power > 0, *rates.T) * 0.25)
                loading = meter.loading_pct.to_numpy().reshape(-1, 3) / 100
                np.testing.assert_allclose(nodes.b1_overload_frac_h, (loading - 1).clip(0).sum(1) * 0.25)
                for name in ("voltage_excess_pu_h", "vuf_excess_pct_h", "overload_frac_h"):
                    self.assertAlmostEqual(nodes[f"b1_{name}"].sum(), metadata["metrics"][f"{name}_b1"])
                self.assertEqual(branches.timestamp.nunique(), 4)
                self.assertIn("bess_b1_soc_frac", devices.columns)
                self.assertIn("bess_b1_a_p_net_kw", devices.columns)

    def test_replay_applies_the_torch_commands_open_loop(self):
        self.assertEqual([c.shape for c in torch_commands("mpc", Config.controller(), 35040, 2)], [(1, 3, 2)] * 2)
        command = np.array([[[5., 0.], [-3., 1.], [0., -2.]]])
        with TemporaryDirectory() as directory, patch("tools.verification.evaluate_controller.torch_commands", return_value=[command] * 4):
            frame = evaluate({"output_root": directory, "step_limit": 4, "replay": "mpc"})
            devices = pd.read_csv(next(Path(directory).rglob("sim_devices_timeseries.csv.gz")))
            report = json.loads(next(Path(directory).rglob("evaluation.json")).read_text())
        self.assertEqual((frame.group.tolist(), report["policy_status"]), (["test"], "replay mpc"))
        executed = devices[[f"bess_b1_{p}_p_net_kw" for p in "abc"]].to_numpy()
        np.testing.assert_allclose(executed, command[..., 0].repeat(4, 0), atol=1e-6)

if __name__ == "__main__":
    unittest.main()
