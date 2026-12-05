"""Replay the MPC on the node load series without a power flow.

The node import is exactly the idle node load plus the BESS power, so the node cost of any
BESS schedule follows from one idle run of the Torch environment (cached in results/<case>/cache/).
"""
import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from ..base import case_folder, node_scope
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


def run(load, prices, weekdays, start, steps, bess, dt, settings, *, perfect=False, idle=False):
    """Replay the MPC on one window; return node cost, degradation cost and terminal SoC settlement."""
    day, horizon = round(24 / dt), settings["horizon_hours"] * round(24 / dt) // 24
    energy, cost, wear = bess["soc_init_frac"] * bess["e_cap_kwh"], 0.0, settings["degradation"]
    for t in range(start, start + steps):
        window = slice(t, min(t + horizon, len(load)))
        if perfect:
            loads = load[window]
        else:
            history = load[max(0, t + 1 - settings["history_days"] * day):t + 1]
            loads = np.concatenate(([load[t]], forecast(history, weekdays[t + 1:window.stop], settings["forecast"],
                                                        day=day, days=settings["forecast_days"])))
        power = 0.0 if idle else plan(loads, prices[window, 0], prices[window, 1], energy, bess, dt,
                                      settings["terminal_price"], wear)[0]
        node = load[t] + power
        cell = (bess["eta_charge"] * power if power > 0 else power / bess["eta_discharge"]) * dt
        energy += cell
        cost += (node * prices[t, 0 if node > 0 else 1] * dt + wear["cycle_cost"] / 2 * abs(cell)
                 + wear["calendar_cost"] * dt * max(energy - wear["calendar_soc"] * bess["e_cap_kwh"], 0.0))
    buy, sell = prices[start + steps - 1]
    return cost + terminal_settlement(bess, energy / bess["e_cap_kwh"], buy, sell)
