"""Compare BESS baselines on cost and grid objectives in the Torch environment (exact power flow).

Windows: training blocks (WINDOWS = "train"), held-out weeks (WINDOWS = "validation") or the
continuous test year (WINDOWS = "test"), each starting at the initial SoC and closed with the
terminal SoC settlement. Metrics at the BESS node, the Torch terms of controllers.objectives: cost (T4 meter
bill + degradation + settlement), voltage outside the case limits, VUF above vuf_max_pct, T4 LV loading above its
rating (summed over the phases), and the share of time the BESS phases
differ by more than PHASE_SPREAD_KVA. Dispatch: net power of the base controller (the economic MPC of a
residual SAC, else the request), requested and executed, per phase and in total (`dispatch_step`).
Results: results/<case>/grid/comparisons/<timestamp>_<windows>/windows.csv and summary.csv.
Run: python -m tools.compare_grid (all CONTROLLERS), or main([...]) for a subset in parallel.
"""
from datetime import datetime, timezone
import sys

import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from controllers import analytic, hold_analytic, residual_analytic
from controllers import edge_mpc, hold_ppo, hold_sac, hold_td3, mpc, ppo, residual_ppo, residual_sac, residual_td3, sac, td3
from controllers.base import case_folder, shared_case
from controllers.episodes import split_episodes
from controllers.mpc import balance
from controllers.mpc.grid import GridView
from controllers.common.demand import MeterForecast
from controllers.normalization import ObservationScaling
from controllers.objectives import COMBINATIONS, Objectives
from controllers.common.settlement import terminal_settlement
from tools.baselines import BASELINES


WINDOWS = "validation"
TEST_YEAR = 2024
# Reported, not enforced: VDE-AR-N 4105 limits the apparent power difference between phases of a
# German LV installation to 4.6 kVA (a local rule; discussed in the results).
PHASE_SPREAD_KVA = 4.6
# A phase whose executed P or Q differs from the request by more than this (kW, kvar) was limited by the
# environment (rating, power or energy limits); smaller differences are numerical rounding.
SATURATION_KW = 1e-6
CONTROLLERS = (*BASELINES, *(f"{kind}_economic_{terms}" for kind in ("mpc", "edge_mpc")
                             for terms in ("voltage", "unbalance", "overload", "voltage_unbalance", "voltage_unbalance_overload")),
               "mpc+volt_var_watt", "mpc+phase_balance")
# Trained agents are named <type>/<objective>/<run>.
LEARNED = {"analytic": analytic, "hold_analytic": hold_analytic, "residual_analytic": residual_analytic,
           "sac": sac, "td3": td3, "ppo": ppo, "residual_sac": residual_sac, "residual_td3": residual_td3,
           "residual_ppo": residual_ppo, "hold_sac": hold_sac, "hold_td3": hold_td3, "hold_ppo": hold_ppo}


def checkpoint_folder(name, root):
    """Resolve <type>/<objective>/<run>[/...] under the case folder."""
    kind, objective, rest = name.split("/", 2)
    return root / objective / kind / rest


def runs(name, root):
    """Expand a trained agent run into its architecture and seed paths; other names stay as they are."""
    kind = name.split("/")[0]
    if "/" not in name or kind not in LEARNED:
        return [name]
    folder = checkpoint_folder(name, root)
    pattern = "seed_*/actor.pt" if kind.startswith("residual_") else "*/seed_*/actor.pt"
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(folder / pattern)
    return [f"{name}/{path.parent.relative_to(folder).as_posix()}" for path in paths]


def policy(name, case, bess, scaling):
    """Callable (measurements) -> (lanes, 3, 2) per-phase BESS power: a trained agent of LEARNED (residual_sac/...,
    sac/<objective>/..., td3, ppo and their residuals), a comparison model of tools.baselines, or "<base>+<rule>".

    "<base>+<rule>": the base controller sets the net power; the rule adds only its reactive power and
    its power moved between phases (its active power minus the phase mean), which need little energy.
    """
    if name.split("/")[0] in LEARNED:
        return LEARNED[name.split("/")[0]].policy(checkpoint_folder(name, case_folder(case.path)) / "actor.pt")
    if name == "mpc+phase_balance":
        return balance.policy(case, bess)
    if "+" in name:
        base, extra = (policy(part, case, bess, scaling) for part in name.split("+"))
        def combined(m):
            command, rule = base(m), extra(m)
            command[..., 0] += rule[..., 0] - rule[..., 0].mean(axis=1, keepdims=True)
            command[..., 1] += rule[..., 1]
            return command
        return combined
    if name.startswith("edge_mpc_"):
        return edge_mpc.policy(case, bess, objectives=tuple(name[9:].split("_")))
    if name.startswith("mpc_") and name != "mpc_perfect":
        return mpc.policy(case, bess, objectives=tuple(name[4:].split("_")))
    return BASELINES[name](case, bess, scaling)


def dispatch_step(base, command, p, q, loss, transfer_loss, dt):
    """Dispatch metrics of one step for each lane.

    base: net power of the base controller (lanes,), kW; command: requested (lanes, 3, 2) P kW and Q kvar;
    p, q: executed per phase; loss: executed inverter loss (kW); transfer_loss: loss per kW moved between phases.
    construction: |requested net - base| (the command itself); deviation: |executed net - requested net| (the
    environment limits); saturated: any phase limited (SATURATION_KW); energy moved between phases and losses (kWh).
    """
    requested, executed = command[..., 0].sum(axis=1), p.sum(axis=1)
    moved = np.minimum(p.clip(0).sum(axis=1), (-p).clip(0).sum(axis=1))
    saturated = ((np.abs(p - command[..., 0]) > SATURATION_KW) | (np.abs(q - command[..., 1]) > SATURATION_KW)).any(axis=1)
    return {"construction_kw": np.abs(requested - base), "deviation_kw": np.abs(executed - requested),
            "phase_deviation_kw": np.abs(p - command[..., 0]).mean(axis=1), "saturated": saturated,
            "transfer_kwh": moved * dt, "transfer_loss_kwh": transfer_loss * moved * dt,
            "q_loss_kwh": (loss - transfer_loss * moved) * dt}


def windows(case, config):
    if WINDOWS in ("train", "validation"):
        return split_episodes(case)[int(WINDOWS == "validation")]
    times = pd.DatetimeIndex(case.timestamps).tz_convert(config.observation_timezone)
    steps = np.flatnonzero(times.year == TEST_YEAR)
    return [{"month": 0, "start_step": int(steps[0]), "episode_steps": len(steps)}]


def evaluate(name, case, config, bess, selected, commands=None):
    """Closed-loop run of one controller on all windows (one lane each); one row of metrics per window.
    commands: a list that receives the (lanes, 3, 2) command of each step (tools.verification.evaluate_controller replays it)."""
    view, scaling = GridView(case, bess), ObservationScaling.from_case(case, bess["bus"])
    objectives = Objectives(config, case, bess)
    report = dict.fromkeys(("voltage", "unbalance", "branch_overload"), 1.0)  # raw excesses of the grid terms
    scope = {config.bess_id: objectives.scope(objectives.economic()), "report": objectives.scope(report)}
    env = MicrogridEnv(case, num_envs=len(selected), device="cpu", dtype=torch.float64, controllers=scope)
    env.select_observation_branches([view.meter])
    demand = MeterForecast(case, bess, vars(config), len(selected))
    bess_nodes = [case.network.nodes.index(f"{bess['bus']}.{phase}") for phase in (1, 2, 3)]
    act, dt = policy(name, case, bess, scaling), case.dt_h
    obs, _ = env.reset(start_step=[w["start_step"] for w in selected], episode_steps=[w["episode_steps"] for w in selected])
    sums, peaks, soc = np.zeros((len(selected), 8)), np.zeros((len(selected), 2)), np.zeros(len(selected))
    dispatch, dispatch_max = {}, np.zeros((len(selected), 2))  # sums of dispatch_step; max deviation, construction
    transfer_loss = 2 * (1 - bess.get("inverter_efficiency", 1.0))
    while obs.active.any():
        previous = obs.previous_bess_pu[:, view.target].numpy() * env.base_kva  # (lanes, 3, 2), q + injected
        meter = -obs.branches.power_kva[:, 0, view.columns].numpy()  # node import per phase (kW, kvar)
        measurements = {"obs": obs, "index": obs.index.numpy(), "soc": obs.bess_soc[:, view.target].numpy(),
                        "voltage": obs.voltage_pu[:, bess_nodes].norm(dim=-1).numpy(),
                        "load": np.stack((meter[..., 0] - previous[..., 0], meter[..., 1] + previous[..., 1]), axis=-1),
                        "previous": previous}
        measurements["forecast"] = demand.predict(range(len(selected)), obs.index.numpy(),
                                                   measurements["load"][..., 0].sum(1))
        command = act(measurements)
        if commands is not None:
            commands.append(command)
        base = getattr(act, "base", command[..., 0].sum(axis=1))  # read with the command, before the index advances
        bess_action = env.zero_bess.clone()
        bess_action[:, view.target] = torch.as_tensor(command, dtype=env.dtype) / env.base_kva
        active = obs.active.numpy()[:, None]
        obs, _, _, _, info = env.step(TensorAction(bess=bess_action), full_info=True)
        d, executed = info["diagnostics"], info["executed_bess"]
        power = -info["branches"].power_kva[:, view.meter, view.columns, 0].sum(1)
        demand.record(range(len(selected)), power.numpy(), executed.active_kw[:, view.target].sum(1).numpy())
        cost = -info["rewards"]["controllers"][config.bess_id].numpy()  # T4 meter bill + wear
        voltage, vuf, overload = (-info["rewards"]["terms"]["report"][term].numpy() * dt for term in report)
        step = dispatch_step(base, command, executed.active_kw[:, view.target].numpy(),
                             executed.reactive_kvar[:, view.target].numpy(),
                             executed.inverter_loss_kw[:, view.target].numpy(), transfer_loss, dt)
        for key, value in step.items():
            dispatch[key] = dispatch.get(key, 0) + np.where(active[:, 0], value, 0)
        dispatch_max = np.where(active, np.maximum(dispatch_max, np.column_stack((step["deviation_kw"], step["construction_kw"]))),
                                dispatch_max)
        loading = d["branch_loading_frac"][:, view.meter, view.columns].numpy().max(axis=1)
        phases = np.hypot(executed.active_kw[:, view.target].numpy(), executed.reactive_kvar[:, view.target].numpy())
        spread = phases.max(axis=1) - phases.min(axis=1)  # apparent power difference between BESS phases (kVA)
        step = np.column_stack((cost, voltage, voltage > 0, vuf, vuf > 0, overload, (overload > 0) * dt,
                                spread > PHASE_SPREAD_KVA))
        sums += np.where(active, step, 0)
        peaks = np.where(active, np.maximum(peaks, np.column_stack((loading, spread))), peaks)
        soc = np.where(active[:, 0], obs.bess_soc[:, view.target].numpy(), soc)
    rows = []
    for lane, window in enumerate(selected):
        buy, sell = case.prices[window["start_step"] + window["episode_steps"] - 1]
        steps, (cost, v_excess, v_time, u_excess, u_time, overload, overload_h, spread_time) = window["episode_steps"], sums[lane]
        rows.append({"controller": name, "month": window["month"], "steps": steps,
                     "cost": cost + terminal_settlement(bess, soc[lane], buy, sell),
                     "voltage_excess_pu_h": v_excess, "voltage_time_pct": 100 * v_time / steps,
                     "vuf_excess_pct_h": u_excess, "vuf_time_pct": 100 * u_time / steps,
                     "overload_frac_h": overload, "overload_hours": overload_h, "loading_max": peaks[lane, 0],
                     "phase_spread_time_pct": 100 * spread_time / steps, "phase_spread_max_kva": peaks[lane, 1],
                     "soc_final": soc[lane],
                     "construction_error_mae_kw": dispatch["construction_kw"][lane] / steps,
                     "construction_error_max_kw": dispatch_max[lane, 1],
                     "net_error_mae_kw": dispatch["deviation_kw"][lane] / steps, "net_error_max_kw": dispatch_max[lane, 0],
                     "net_error_kwh": dispatch["deviation_kw"][lane] * dt,
                     "phase_error_mae_kw": dispatch["phase_deviation_kw"][lane] / steps,
                     "saturation_time_pct": 100 * dispatch["saturated"][lane] / steps,
                     "transfer_kwh": dispatch["transfer_kwh"][lane], "transfer_loss_kwh": dispatch["transfer_loss_kwh"][lane],
                     "q_loss_kwh": dispatch["q_loss_kwh"][lane]})
    return rows


def main(names=CONTROLLERS):
    config = mpc.Config()
    case = shared_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    selected = windows(case, config)
    root = case_folder(config.case_path)
    frame = pd.DataFrame(row for name in names for run in runs(name, root)
                         for row in evaluate(run, case, config, bess, selected))
    summary = frame.groupby("controller", sort=False).agg(
        cost=("cost", "sum"), voltage_excess_pu_h=("voltage_excess_pu_h", "sum"), vuf_excess_pct_h=("vuf_excess_pct_h", "sum"),
        overload_frac_h=("overload_frac_h", "sum"), overload_hours=("overload_hours", "sum"), loading_max=("loading_max", "max"),
        phase_spread_max_kva=("phase_spread_max_kva", "max"), construction_error_max_kw=("construction_error_max_kw", "max"),
        net_error_max_kw=("net_error_max_kw", "max"), net_error_kwh=("net_error_kwh", "sum"),
        transfer_kwh=("transfer_kwh", "sum"), transfer_loss_kwh=("transfer_loss_kwh", "sum"), q_loss_kwh=("q_loss_kwh", "sum"))
    weights = frame["steps"] / frame.groupby("controller")["steps"].transform("sum")
    for column in ("voltage_time_pct", "vuf_time_pct", "phase_spread_time_pct", "construction_error_mae_kw",
                   "net_error_mae_kw", "phase_error_mae_kw", "saturation_time_pct"):
        summary[column] = (frame[column] * weights).groupby(frame["controller"], sort=False).sum()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = root / "grid" / "comparisons" / f"{stamp}_{WINDOWS}_{'_'.join(names).replace('/', '-') if len(names) < 3 else 'all'}"
    output.mkdir(parents=True)
    frame.to_csv(output / "windows.csv", index=False)
    w = Objectives(config, case, bess).weights
    costs = dict(economic=summary.cost, voltage=w["voltage"] * summary.voltage_excess_pu_h,
                 unbalance=w["unbalance"] * summary.vuf_excess_pct_h, overload=w["overload"] * summary.overload_frac_h)
    for terms in COMBINATIONS:
        summary["cost_" + "_".join(terms)] = sum(costs[k] for k in terms)
    summary["combined_cost"] = summary.cost_economic_voltage_unbalance_overload
    summary.to_csv(output / "summary.csv")
    seeds = summary[summary.index.str.contains(r"/seed_\d+$")].copy()
    if not seeds.empty:
        seeds.index = seeds.index.str.rsplit("/seed_", n=1, expand=True).set_names(["controller", "seed"])
        seeds.to_csv(output / "seeds.csv")
        seeds.groupby(level=0).agg(["mean", "std", "min", "max"]).to_csv(output / "statistics.csv")
    print(summary.round(3).to_string())
    print(f"results in {output}")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or CONTROLLERS)
