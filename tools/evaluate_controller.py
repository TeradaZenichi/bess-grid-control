"""OpenDSS cross-check by local calendar year: the economic MPC in closed loop, or (evaluation.replay) the per-phase
commands any tools.compare_grid controller gave in the Torch environment, applied open loop.

Per step and BESS (node_costs.csv.gz) and per year (metrics): the T4 meter bill and the voltage, VUF and T4
overload excesses at the BESS node, computed from the raw OpenDSS measurements with the numpy penalties of
controllers.objectives (the same definitions as the Torch terms of tools.compare_grid)."""
import csv
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import shutil
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from controllers.base import Config, node_scope, shared_case
from controllers.mpc.node_cost import NodeCostMPC, meter_kw
from controllers.normalization import ObservationScaling
from controllers.objectives import Objectives
from opendss_environment import Action, EnvironmentConfig, MicrogridEnv, PhaseAction, Reward
from opendss_environment.results_scripts.summary import save_summary


ROOT = Path(__file__).resolve().parents[1]
PROGRESS_STEPS = 3504


def year_windows(config, groups=None):
    case = Path(config.case_path)
    source = json.loads(case.read_text(encoding="utf-8"))
    timestamps = pd.to_datetime(pd.read_csv(case.parent / source["files"]["demand"],
                                          usecols=["timestamp"])["timestamp"], utc=True)
    years = timestamps.dt.tz_convert(config.observation_timezone).dt.year.to_numpy()
    windows = []
    for group, selected_years in config.evaluation["years"].items():
        if groups is not None and group not in groups:
            continue
        for year in selected_years:
            indices = np.flatnonzero(years == year)
            steps = min(len(indices), config.evaluation["step_limit"] or len(indices))
            windows.append((group, year, int(indices[0]), steps, len(indices)))
    return windows


class Replay:
    """Per-phase commands recorded by tools.compare_grid in the Torch environment, applied open loop."""

    def __init__(self, bess, scaling, commands):
        self.id, self.bus, self.scaling, self.commands = bess["id"], bess["bus"], scaling, iter(commands)
        self.config, self.extra_features = SimpleNamespace(bus=None), ()

    def act(self, observation, objective=None):
        p, q = next(self.commands)[0].T / observation["base"]["s_base_kva"]
        return PhaseAction(dict(zip("abc", p.tolist())), dict(zip("abc", q.tolist())))


def torch_commands(name, config, start, steps):
    """Commands of a tools.compare_grid controller (e.g. residual_sac/<run>/seed_42) over one Torch window."""
    from tools import compare_grid
    case, commands = shared_case(config.case_path), []
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    window = {"month": 0, "start_step": start, "episode_steps": steps}
    compare_grid.evaluate(name, case, Config.controller("mpc"), bess, [window], commands)
    return commands


EXCESSES = ("voltage_excess_pu_h", "vuf_excess_pct_h", "overload_frac_h")  # as tools.compare_grid


def node_metrics(objectives, info, meter):
    """T4 bill and grid excesses of one BESS node over one OpenDSS step (meter: T4 import in kW)."""
    voltages, angles, prices = info["bus_voltages_pu"], info["bus_angles_deg"], info["observation_before"]["grid"]
    v = np.array([[voltages[bus][p] for p in "abc"] for bus in objectives.buses])
    phasors = v * np.exp(1j * np.deg2rad([[angles[bus][p] for p in "abc"] for bus in objectives.buses]))
    element, terminal = objectives.meter
    loading = [row["loading_pct"] / 100 for row in info["branch_measurements"]
               if row["element"].lower() == element.lower() and row["terminal"] == terminal]
    return {"cost": float(objectives.bill(meter, prices["buy_price_per_kwh"], prices["sell_price_per_kwh"])),
            "voltage_excess_pu_h": float(objectives.voltage_excess(v.ravel())),
            "vuf_excess_pct_h": float(objectives.vuf_excess(phasors)),
            "overload_frac_h": float(objectives.overload_excess(loading))}


def run_year(config, group, year, start, steps, expected_steps, folder, *, replay=None):
    started = perf_counter()
    folder.mkdir(parents=True)
    env = MicrogridEnv(EnvironmentConfig(config.case_path, steps, start_step=start))
    try:
        observation, _ = env.reset(seed=config.seed)
        if replay:
            bess = config.bess(env.data)
            policies = [Replay(bess, ObservationScaling.from_environment(env, bess["bus"]),
                               torch_commands(replay, config, start, steps))]
        else:
            policies = [NodeCostMPC(device, config.evaluation["controller_settings"],
                                    scaling=ObservationScaling.from_environment(env, device["bus"]))
                        for device in env.data["devices"].get("bess", [])]
        env.reward_function = Reward(controllers={policy.id: {"devices": {"bess": [policy.id]}}
                                                  | node_scope(policy.bus, env.current_bus_voltages_pu)
                                                  for policy in policies})
        case, devices = shared_case(config.case_path), {device["id"]: device for device in env.data["devices"]["bess"]}
        objectives = {policy.id: Objectives(config, case, devices[policy.id]) for policy in policies}
        node_costs = []
        with gzip.open(folder / "branches.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
            writer = None
            for step in range(steps):
                commands = {}
                for policy in policies:
                    local = env.observe_controller(policy.config.bus or policy.bus, {"bess": [policy.id]},
                                                   extra_features=policy.extra_features, observation=observation)
                    commands[policy.id] = policy.act(local, {})
                observation, _, terminated, truncated, info = env.step(env.compose_actions(Action(bess=commands)))
                flows = info["branch_measurements"]
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=["timestamp", *flows[0]])
                    writer.writeheader()
                writer.writerows({"timestamp": info["timestamp"], **flow} for flow in flows)
                costs = {"timestamp": info["timestamp"]}
                for policy in policies:
                    meter = meter_kw(flows, policy.scaling)
                    node = node_metrics(objectives[policy.id], info, meter)
                    costs[policy.id] = node.pop("cost")
                    costs |= {f"{policy.id}_{name}": value for name, value in node.items()}
                    if not replay:
                        executed = sum(info["executed_action"]["bess"][policy.id]["p_net_pu"].values())
                        policy.demand.record([0], np.array([meter]), executed * policy.scaling.s_base_kva)
                node_costs.append(costs)
                if (step + 1) % PROGRESS_STEPS == 0:
                    print(f"[{group}/{year}] {step + 1}/{steps}; {perf_counter() - started:.1f}s", flush=True)
                if terminated or truncated:
                    break
        results = env.get_episode_results()
        summary = save_summary(results, folder)
        costs = pd.DataFrame(node_costs)
        costs.to_csv(folder / "node_costs.csv.gz", index=False)
        for path in folder.glob("sim_*_timeseries.csv"):
            with path.open("rb") as source, gzip.open(path.with_suffix(".csv.gz"), "wb", compresslevel=1) as target:
                shutil.copyfileobj(source, target)
            path.unlink()
        diagnostics = env.results.diagnostics
        buses = env.results.phase_voltages_pu
        voltage = np.asarray([[phases[p] for p in "abc"] for phases in buses.values()])
        angles = np.asarray([[env.results.phase_angles_deg[bus][p] for p in "abc"] for bus in buses])
        phasors, a = voltage * np.exp(1j * np.deg2rad(angles)), np.exp(2j * np.pi / 3)
        vuf = 100 * np.abs(phasors[:, 0] + a**2 * phasors[:, 1] + a * phasors[:, 2]) / np.abs(
            phasors[:, 0] + a * phasors[:, 1] + a**2 * phasors[:, 2])
        metrics = {
            "group": group, "year": year, "steps": env.idx, "expected_steps": expected_steps,
            "complete_year": env.idx == expected_steps, "feeder_cost": summary["cost"]["total_energy_cost"],
            **summary["energy"], **summary["voltage_pu"], "maximum_vuf_pct": float(vuf.max()),
            "voltage_violation_hours": sum(row["voltage_violations"] > 0 for row in diagnostics) * env.dt,
            "branch_overload_hours": sum(row["branch_overloads"] > 0 for row in diagnostics) * env.dt,
            **{f"node_cost_{policy.id}": float(costs[policy.id].sum()) for policy in policies},
            **{f"{name}_{policy.id}": float(costs[f"{policy.id}_{name}"].sum()) for policy in policies for name in EXCESSES},
            **{f"final_soc_{device.id}": device.soc for device in env.bess_list},
            "elapsed_seconds": perf_counter() - started,
        }
        metadata = {
            "controller_type": config.controller_type,
            "policy_status": f"replay {replay}" if replay else "mpc",
            "config": vars(config), "start_step": start, "start": results["timestamps"].iloc[0].isoformat(),
            "end_exclusive": (results["timestamps"].iloc[-1] + pd.Timedelta(hours=env.dt)).isoformat(),
            "reset_each_year": True, "devices": env.data["devices"],
            "controller_settings": {policy.id: vars(policy.config) for policy in policies},
            "scaling": {policy.id: vars(policy.scaling) for policy in policies}, "metrics": metrics,
        }
        (folder / "evaluation.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        print(f"[{group}/{year}] saved {env.idx} steps in {metrics['elapsed_seconds']:.1f}s", flush=True)
        return metrics
    finally:
        env.close()


def evaluate(settings=None, groups=None):
    config = Config.controller()
    config.evaluation.update(settings or {})
    replay = config.evaluation.get("replay")  # a tools.compare_grid controller, e.g. residual_sac/<run>/seed_42
    groups = ("test",) if replay and groups is None else groups
    policy_config = Config.controller(settings=config.evaluation["controller_settings"] | {
        "case_path": config.case_path, "seed": config.seed,
    })
    run = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    trial = f"replay_{replay.replace('/', '-')}_{run}" if replay else f"evaluation_{run}"
    output = policy_config.output_path(trial, root=ROOT / config.evaluation["output_root"])
    rows = [run_year(config, group, year, start, steps, expected, output / group / str(year), replay=replay)
            for group, year, start, steps, expected in year_windows(config, groups)]
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "comparison.csv", index=False)
    print(frame[["group", "year", "steps", "feeder_cost", "minimum_voltage", "maximum_vuf_pct"]].to_string(index=False))
    print(f"Evaluation: {output}")
    return frame


if __name__ == "__main__":
    evaluate()
