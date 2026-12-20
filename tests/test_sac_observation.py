"""Observation scaling from the network, and a named controller observation shared by other tests."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from controllers.normalization import ObservationScaling
from opendss_environment import EnvironmentConfig, MicrogridEnv


ROOT = Path(__file__).resolve().parents[1]
BESS = json.loads((ROOT / "data/switzerland/5bus_v3/devices.json").read_text())["bess"][0]
SCALING = ObservationScaling(
    voltage_deviation_ref_pu=0.05, vuf_ref_pct=2.0, price_ref_per_kwh=0.2,
    s_base_kva=1000.0, bus=BESS["bus"], v_base_ln_kv=0.22,
    meter_element="Transformer.t4", meter_terminal=2, meter_s_kva=125.0, meter_phases=3,
)


def sample(step=0):
    return {
        "units": "pu", "controller": {"bus": BESS["bus"]}, "dt_h": 0.25,
        "timestamp": (datetime(2023, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=15 * step)).isoformat(),
        "bus": {"v_before_pu": dict.fromkeys("abc", 1),
                "angle_before_deg": dict(zip("abc", (0, -120, 120)))},
        "components": {"bess": {"b1": {"bus": BESS["bus"], "phases": list("abc"),
            "soc_before_frac": 0.5, "previous_p_pu": dict.fromkeys("abc", 0.01),
            "previous_q_pu": dict.fromkeys("abc", 0.005)}}},
        "branches": [{"bus": BESS["bus"], "element": "Transformer.t4", "terminal": 2,
                      "phase": p, "p_flow_pu": -0.02, "q_flow_pu": -0.01,
                      "current_a": 90, "loading_pct": 24} for p in "cba"],
        "grid": {"buy_price_per_kwh": 0.2, "sell_price_per_kwh": 0.04},
    }


class ScalingTest(unittest.TestCase):
    def test_network_references_read_ratings_without_solving_or_advancing(self):
        env = MicrogridEnv(EnvironmentConfig(ROOT / "data/switzerland/5bus_v3/config.json", 2))
        self.addCleanup(env.close)
        env.reset(seed=42)
        dss = env.dss._dss
        active = (dss.CktElement.Name(), dss.Bus.Name(), dss.Transformers.Name(), dss.Transformers.Wdg())
        original = env.observe()
        with patch.object(env.dss.solution, "solve") as solve:
            t2 = ObservationScaling.from_environment(env, "bus_002_lv")
            t4 = ObservationScaling.from_environment(env, "bus_004_lv")
            line = ObservationScaling.from_environment(env, "bus_004", "Line.line_003_004")
            solve.assert_not_called()
        self.assertEqual((t2.meter_s_kva, t4.meter_s_kva), (400, 125))
        self.assertAlmostEqual(line.meter_s_kva, 600)
        self.assertEqual(t4.meter_terminal, 2)
        self.assertEqual(t4.v_base_ln_kv, 0.22)
        self.assertEqual(t4.voltage_deviation_ref_pu, 0.05)
        self.assertEqual(t4.vuf_ref_pct, 2)
        self.assertEqual(t4.price_ref_per_kwh, 0.2)
        self.assertEqual(env.idx, 0)
        self.assertEqual(env.observe(), original)
        self.assertEqual((dss.CktElement.Name(), dss.Bus.Name(), dss.Transformers.Name(), dss.Transformers.Wdg()), active)


if __name__ == "__main__":
    unittest.main()
