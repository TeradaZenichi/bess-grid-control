"""Try controllers.mpc.balance on one validation week: one day hour by hour, then the week against the idle battery and the
economic MPC. Run: python -m tools.try_balance
"""
import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from controllers import mpc
from controllers.base import shared_case
from controllers.episodes import split_episodes
from controllers.mpc import balance
from controllers.mpc.grid import GridView
from controllers.common.demand import MeterForecast
from controllers.objectives import Objectives
from controllers.common.settlement import terminal_settlement


WEEK, DAY = 0, 2  # validation week (0 to 11) and day of that week printed hour by hour (0 to 6)
GRID = {"voltage": 1.0, "unbalance": 1.0, "branch_overload": 1.0}  # raw excesses


def simulate(act, case, bess, config, window):
    """Closed loop of one controller; per step: load, battery and grid power per phase (kW), SoC, cost and excesses."""
    view, objectives, dt = GridView(case, bess), Objectives(config, case, bess), case.dt_h
    scopes = {"cost": objectives.scope(objectives.economic()), "grid": objectives.scope(GRID)}
    env = MicrogridEnv(case, num_envs=1, device="cpu", dtype=torch.float64, controllers=scopes)
    env.select_observation_branches([view.meter])
    demand, rows = MeterForecast(case, bess, vars(config), 1), []
    obs, _ = env.reset(start_step=[window["start_step"]], episode_steps=[window["episode_steps"]])
    while obs.active.any():
        # Measurements before acting: transformer meter without the battery (kW, kvar), SoC and load forecast.
        previous = obs.previous_bess_pu[:, view.target].numpy() * env.base_kva
        meter = -obs.branches.power_kva[:, 0, view.columns].numpy()
        load = np.stack((meter[..., 0] - previous[..., 0], meter[..., 1] + previous[..., 1]), axis=-1)
        index, soc = obs.index.numpy(), obs.bess_soc[:, view.target].numpy()
        command = act({"index": index, "soc": soc, "load": load,
                       "forecast": demand.predict([0], index, load[..., 0].sum(1))})
        action = env.zero_bess.clone()
        action[:, view.target] = torch.as_tensor(command) / env.base_kva
        obs, _, _, _, info = env.step(TensorAction(bess=action), full_info=True)
        battery = info["executed_bess"].active_kw[0, view.target].numpy()
        grid = -info["branches"].power_kva[0, view.meter, view.columns, 0].numpy()
        demand.record([0], grid.sum(keepdims=True), battery.sum(keepdims=True))
        cost = -info["rewards"]["controllers"]["cost"].item()
        excess = [-info["rewards"]["terms"]["grid"][term].item() * dt for term in GRID]
        rows.append([*(grid - battery), *battery, *grid, 100 * obs.bess_soc[0, view.target].item(), cost, *excess])
    buy, sell = case.prices[window["start_step"] + window["episode_steps"] - 1]
    rows[-1][10] += terminal_settlement(bess, rows[-1][9] / 100, buy, sell)
    names = [f"{name}_{phase}" for name in ("load", "battery", "grid") for phase in "ABC"]
    return pd.DataFrame(rows, columns=[*names, "soc_%", "cost", "voltage", "unbalance", "overload"])


def main():
    config = mpc.Config()
    case = shared_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    window = split_episodes(case)[1][WEEK]
    controllers = {"idle": lambda m: np.zeros((1, 3, 2)), "mpc": mpc.policy(case, bess), "balance": balance.policy(case, bess)}
    results = {name: simulate(act, case, bess, config, window) for name, act in controllers.items()}

    times = pd.DatetimeIndex(case.timestamps[window["start_step"]:][:window["episode_steps"]]).tz_convert(config.observation_timezone)
    day = results["balance"].set_index(times).iloc[96 * DAY:96 * (DAY + 1):4, :10]
    print(f"{times[96 * DAY]:%Y-%m-%d}, balance, kW per phase (battery: + charge, - discharge)")
    print(day.set_index(day.index.strftime("%H:%M")).round(1).to_string())
    print("\nWeek: cost (CHF), voltage (pu.h), unbalance (%.h), overload")
    print(pd.DataFrame({name: table.iloc[:, 10:].sum() for name, table in results.items()}).T.round(3).to_string())


if __name__ == "__main__":
    main()
