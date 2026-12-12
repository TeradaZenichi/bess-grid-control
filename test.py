"""Compare controllers on the test year in the Torch environment.

Continuous operation over the test year (one window), starting at the initial SoC and closed
with the same terminal SoC settlement as the SAC validation. Shorter windows add one
settlement per window, which values the energy left at each window end at the sell price.
Controllers: idle battery, MPC (forecast),
MPC with a perfect forecast (upper reference) and every SAC checkpoint of RUN.
Results: results/<case>/<objective>/comparisons/<timestamp>_test/windows.csv and summary.csv.
"""
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import load_case

from controllers.base import Config as ControllerConfig, case_folder
from controllers.mpc.replay import current_load, node_load, run
from controllers.sac import Config, trainer
from controllers.sac.torch_collection import TorchCollector


TEST_YEAR = 2024
WINDOW_STEPS = None  # None: the whole year as one window; 672: weekly windows
RUN = "confirm_v1"  # SAC checkpoints in results/<case>/<objective>/sac/<RUN>/<architecture>/seed_*/actor.pt


def test_windows(case, timezone_name):
    times = pd.DatetimeIndex(case.timestamps).tz_convert(timezone_name)
    steps = np.flatnonzero(times.year == TEST_YEAR)
    length = WINDOW_STEPS or len(steps)
    return [{"month": int(times[start].month), "start_step": int(start),
             "episode_steps": int(min(length, steps[-1] + 1 - start))}
            for start in range(steps[0], steps[-1] + 1, length)]


def sac(path, windows):
    """Adjusted cost of one SAC checkpoint on every window, all windows as parallel lanes."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    specialist = trainer(checkpoint["settings"] | {"case_path": Config().case_path})
    _, _, scopes = specialist.prepare()
    specialist.actor.load_state_dict(checkpoint["actor"])
    specialist.validation, specialist.validator = windows, TorchCollector(specialist, len(windows), scopes)
    return [row["adjusted_cost"] for row in specialist.evaluate(actor=specialist.actor.eval())["monthly"]]


if __name__ == "__main__":
    config = Config()
    case = load_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    windows = test_windows(case, config.observation_timezone)
    settings = vars(ControllerConfig.controller("mpc"))
    load, prices = node_load(case, bess), np.asarray(case.prices)
    weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(config.observation_timezone).day_of_week.to_numpy()

    rows = pd.DataFrame(windows)
    current = current_load(case, bess, config.observation_timezone)  # current-step load, SAC information
    for name, options in (("idle", {"idle": True}), ("mpc", {"current": current}), ("mpc_perfect", {"perfect": True})):
        rows[name] = [run(load, prices, weekdays, window["start_step"], window["episode_steps"], bess, case.dt_h,
                          settings, **options) for window in windows]
    for path in sorted(config.output_path(RUN).parent.glob("seed_*/actor.pt")):
        rows[f"sac_{path.parent.name}"] = sac(path, windows)

    totals = rows.drop(columns=["month", "start_step", "episode_steps"]).sum()
    gain = totals["idle"] - totals
    summary = pd.DataFrame({"adjusted_cost": totals, "gain_vs_idle": gain,
                            "share_of_perfect_mpc_pct": 100 * gain / gain["mpc_perfect"]})
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = case_folder(config.case_path) / config.reward_term / "comparisons" / f"{stamp}_test"
    output.mkdir(parents=True)
    rows.to_csv(output / "windows.csv", index=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(2).to_string())
    print(f"{len(windows)} windows of {TEST_YEAR}; results in {output}")
