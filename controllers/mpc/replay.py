"""Replay the MPC on the node load series without a power flow.

The node import is exactly the idle node load plus the BESS power, so the node cost of any
BESS schedule follows from one idle run of the Torch environment (cached in results/<case>/cache/).
When it decides, the MPC has the information of the SAC: the node load of the past intervals (meter
data) and the meter measured at the start of the step. `current_load` turns them into an estimate of
the load over the current step; the rest of the horizon is forecast from the past. `perfect` gives it
the true load over the horizon (upper reference).
"""
import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from ..base import case_folder, node_scope
from ..episodes import split_episodes
from ..normalization import ObservationScaling
from ..sac.train import terminal_settlement
from .forecast import forecast
from .node_cost import plan


LANES = 64


def node_load(case, bess):
    """Node import (kW) with the BESS idle, recovered from the node cost of each step."""
    path = case_folder(case.path) / "cache" / f"node_meter_load_{bess['id']}.csv.gz"
    if path.exists():
        return pd.read_csv(path)["load_kw"].to_numpy()
    scope = {bess["id"]: {"devices": {"bess": [bess["id"]]}}
             | node_scope(bess["bus"], (item.rsplit(".", 1)[0] for item in case.network.nodes))}
    env = MicrogridEnv(case, num_envs=LANES, device="cpu", dtype=torch.float64, controllers=scope)
    steps = len(case.timestamps)
    length = -(-steps // LANES)
    starts = [min(lane * length, steps - 1) for lane in range(LANES)]
    env.reset(start_step=starts, episode_steps=[min(length, steps - start) for start in starts])
    load = np.zeros(steps)
    for k in range(length):
        _, _, _, _, info = env.step(TensorAction(), full_info=False)
        reward = info["rewards"]["controllers"][bess["id"]].numpy()
        for lane, start in enumerate(starts):
            if start + k < min(start + length, steps):
                buy, sell = case.prices[start + k]
                load[start + k] = -reward[lane] / case.dt_h / (buy if reward[lane] < 0 else sell)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": case.timestamps, "load_kw": load}).to_csv(path, index=False)
    return load


def measured_load(case, bess):
    """Node import (kW) measured at the start of each step with the BESS idle, what the SAC observes: new
    loads, devices (PV, EVs) still at their previous operating point (cached)."""
    path = case_folder(case.path) / "cache" / f"node_meter_load_measured_{bess['id']}.csv.gz"
    if path.exists():
        return pd.read_csv(path)["load_kw"].to_numpy()
    scaling, network = ObservationScaling.from_case(case, bess["bus"]), case.network
    meter = next(index for index, item in enumerate(network.elements) if item.name.lower() == scaling.meter_element.lower())
    element = network.elements[meter]
    positions = range((scaling.meter_terminal - 1) * element.conductors, scaling.meter_terminal * element.conductors)
    columns = [position for position in positions if element.nodes[position] >= 0
               and network.nodes[element.nodes[position]].rsplit(".", 1)[1] in "123"]
    env = MicrogridEnv(case, num_envs=LANES, device="cpu", dtype=torch.float64)
    steps = len(case.timestamps)
    length = -(-steps // LANES)
    starts = [min(lane * length, steps - 1) for lane in range(LANES)]
    env.reset(start_step=starts, episode_steps=[min(length, steps - start) for start in starts])
    load = np.zeros(steps)
    for k in range(length):
        obs = env.observe()
        imported = -env.sim.diagnostics.terminals(obs.voltage_pu).power_kva[:, meter, columns, 0].sum(dim=1).numpy()
        env.step(TensorAction(), full_info=False)
        for lane, start in enumerate(starts):
            if start + k < min(start + length, steps):
                load[start + k] = imported[lane]
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"timestamp": case.timestamps, "load_kw": load}).to_csv(path, index=False)
    return load


def current_load(case, bess, timezone_name):
    """Estimate of the node load over each step from what is known when deciding (kW): the meter at the start
    of the step and one step before, the load of the past intervals (1, 2, 4 steps and one day before) and the
    calendar; least squares on the training windows."""
    from ..sac.observation import calendar_features  # late import: sac imports this module
    load, measured = node_load(case, bess), measured_load(case, bess)
    x = np.column_stack((measured, np.roll(measured, 1), *(np.roll(load, lag) for lag in (1, 2, 4, 96)),
                         calendar_features(case.timestamps, timezone_name), np.ones(len(load))))
    train = np.concatenate([np.arange(w["start_step"], w["end_step_exclusive"]) for w in split_episodes(case)[0]])
    return x @ np.linalg.lstsq(x[train], load[train], rcond=None)[0]


def node_forecast(case, bess, settings, timezone_name):
    """MPC forecast of the node load for the next 24 h at every step, from the past intervals only, as hourly
    means (kW, cached)."""
    path = case_folder(case.path) / f"cache/node_forecast_past_{settings['forecast']}_{settings['forecast_days']}.npy"
    if path.exists():
        return np.load(path)
    load, day = node_load(case, bess), round(24 / case.dt_h)
    weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(timezone_name).day_of_week.to_numpy()
    history, result = settings["history_days"] * day, np.zeros((len(load), 24))
    for t in range(len(load)):
        future = weekdays[np.minimum(np.arange(t, t + day), len(load) - 1)]  # this step and the next day minus one
        values = forecast(load[max(0, t - history):max(t, 1)], future, settings["forecast"], day=day,
                          days=settings["forecast_days"])
        result[t] = values.reshape(24, -1).mean(axis=1)
    np.save(path, result)
    return result


def run(load, prices, weekdays, start, steps, bess, dt, settings, *, current=None, perfect=False, idle=False,
        record=None):
    """Replay the MPC on one window; return node cost, degradation cost and terminal SoC settlement.

    current: estimate of the load over each step (`current_load`); without it the current step is forecast
    from the past like the rest of the horizon. record: list that receives (power kW, SoC before) of each step.
    """
    day, horizon = round(24 / dt), settings["horizon_hours"] * round(24 / dt) // 24
    energy, cost, wear = bess["soc_init_frac"] * bess["e_cap_kwh"], 0.0, settings["degradation"]
    for t in range(start, start + steps):
        window = slice(t, min(t + horizon, len(load)))
        if perfect:
            loads = load[window]
        else:
            history = load[max(0, t - settings["history_days"] * day):max(t, 1)]  # past intervals only (t = 0: its own)
            loads = forecast(history, weekdays[t:window.stop], settings["forecast"], day=day, days=settings["forecast_days"])
            if current is not None:
                loads[0] = current[t]
        power = 0.0 if idle else plan(loads, prices[window, 0], prices[window, 1], energy, bess, dt,
                                      settings["terminal_price"], wear)[0]
        if record is not None:
            record.append((power, energy / bess["e_cap_kwh"]))
        node = load[t] + power
        cell = (bess["eta_charge"] * power if power > 0 else power / bess["eta_discharge"]) * dt
        energy += cell
        cost += (node * prices[t, 0 if node > 0 else 1] * dt + wear["cycle_cost"] / 2 * abs(cell)
                 + wear["calendar_cost"] * dt * max(energy - wear["calendar_soc"] * bess["e_cap_kwh"], 0.0))
    buy, sell = prices[start + steps - 1]
    return cost + terminal_settlement(bess, energy / bess["e_cap_kwh"], buy, sell)


def base_schedule(case, bess, settings, timezone_name):
    """Economic MPC power (kW) and SoC before each step of the training and validation windows, each window
    replayed from the initial SoC with decision-time information (cached); zero outside the windows."""
    path = case_folder(case.path) / "cache" / f"mpc_schedule_{bess['id']}.npz"
    if not path.exists():
        load, schedule = node_load(case, bess), np.zeros((len(case.timestamps), 2))
        weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(timezone_name).day_of_week.to_numpy()
        current = current_load(case, bess, timezone_name)
        for window in (window for windows in split_episodes(case) for window in windows):
            record = []
            run(load, case.prices, weekdays, window["start_step"], window["episode_steps"], bess, case.dt_h, settings,
                current=current, record=record)
            schedule[window["start_step"]:window["start_step"] + window["episode_steps"]] = record
        np.savez(path, power=schedule[:, 0], soc=schedule[:, 1])
    data = np.load(path)
    return data["power"], data["soc"]
