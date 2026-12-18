"""Choose the MPC forecast and terminal price on the training windows (not a unit test).

Run from the repository root:  python -m tests.mpc_forecast
The MPC is replayed on the idle node load series (see controllers/mpc/replay.py).
"""
import numpy as np
import pandas as pd
from powerflow_torch_environment import load_case

from controllers.base import Config as ControllerConfig
from controllers.episodes import split_episodes
from controllers.mpc.forecast import METHODS, forecast
from controllers.mpc.replay import current_load, node_load, run
from controllers.sac import Config


TERMINAL_PRICES = (0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22)  # ewz: low 0.151-0.174, high 0.259-0.279


def total(windows, *args, **kwargs):
    return sum(run(*args[:3], window["start_step"], window["episode_steps"], *args[3:], **kwargs) for window in windows)


if __name__ == "__main__":
    config = Config()
    case = load_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    settings = vars(ControllerConfig.controller("mpc"))
    episodes, validation = split_episodes(case)
    load, prices, dt = node_load(case, bess), np.asarray(case.prices), case.dt_h
    current = current_load(case, bess, config.observation_timezone)  # current-step load, SAC information
    weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(config.observation_timezone).day_of_week.to_numpy()
    horizon = settings["horizon_hours"] * round(24 / dt) // 24

    # 1. Forecast error on the training windows (24 h ahead, every hour).
    history = settings["history_days"] * 96
    starts = [(window["start_step"], t) for window in episodes
              for t in range(window["start_step"] + 96, window["end_step_exclusive"] - horizon, 4)]
    print(f"Forecast MAE on {len(starts)} training starts (kW, mean load {load.mean():.1f} kW):")
    errors = {}
    for method in METHODS:
        for days in ((2, 4, 6) if method == "similar_days" else (None,)):
            predicted = [forecast(load[max(start, t + 1 - history):t + 1], weekdays[t + 1:t + horizon], method, days=days or 4)
                         for start, t in starts]
            mae = np.mean([np.abs(p - load[t + 1:t + horizon]).mean() for p, (_, t) in zip(predicted, starts)])
            errors[(method, days)] = mae
            print(f"  {method:13s} {days or '':>2}  {mae:6.2f}")
    settings["forecast"], settings["forecast_days"] = min(errors, key=errors.get)
    settings["forecast_days"] = settings["forecast_days"] or 4

    # 2. Terminal price on the training windows.
    costs = {price: total(episodes, load, prices, weekdays, bess, dt, settings | {"terminal_price": price},
                   current=current)
             for price in TERMINAL_PRICES}
    print("Training cost by terminal price:", {price: round(cost, 2) for price, cost in costs.items()})
    settings["terminal_price"] = min(costs, key=costs.get)
    print("Chosen:", {key: settings[key] for key in ("forecast", "forecast_days", "terminal_price")})

    # 3. Validation weeks, same adjusted cost as the SAC validation.
    idle = total(validation, load, prices, weekdays, bess, dt, settings, idle=True)
    mpc = total(validation, load, prices, weekdays, bess, dt, settings, current=current)
    best = total(validation, load, prices, weekdays, bess, dt, settings, perfect=True)
    print(f"Validation adjusted cost: idle {idle:.2f} | MPC {mpc:.2f} | MPC perfect forecast {best:.2f}")
