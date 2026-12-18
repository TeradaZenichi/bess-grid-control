"""Compare BESS baselines on cost and grid objectives in the Torch environment (exact power flow).

Windows: training blocks (WINDOWS = "train"), held-out weeks (WINDOWS = "validation") or the
continuous test year (WINDOWS = "test"), each starting at the initial SoC and closed with the
terminal SoC settlement. Metrics at the BESS node (busbar and the feeders behind the transformer):
cost (node energy + degradation + settlement), voltage outside the case limits, VUF above
vuf_max_pct, transformer meter loading above its rating, and the share of time the BESS phases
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

from controllers import rules
from controllers.base import Config, case_folder, node_scope, shared_case, wear_terms
from controllers.episodes import split_episodes
from controllers.mpc.grid import EconomicMPC, EdgeMPC, GridView
from controllers.mpc.replay import MeterForecast, meter_reward
from controllers.normalization import ObservationScaling
from controllers.residual_sac import trainer as residual_trainer
from controllers.sac import trainer
from controllers.sac.torch_collection import stack_states
from controllers.sac.train import terminal_settlement


WINDOWS = "validation"
TEST_YEAR = 2024
OBJECTIVES = ("voltage", "unbalance", "overload")
# Reported, not enforced: VDE-AR-N 4105 limits the apparent power difference between phases of a
# German LV installation to 4.6 kVA (a local rule; discussed in the results).
PHASE_SPREAD_KVA = 4.6
# A phase whose executed P or Q differs from the request by more than this (kW, kvar) was limited by the
# environment (rating, power or energy limits); smaller differences are numerical rounding.
SATURATION_KW = 1e-6
CONTROLLERS = ("idle", "mpc", "mpc_perfect", "volt_var_watt", "phase_balance", "peak_shaving",
               *(f"edge_{name}" for name in (*OBJECTIVES, "all")), "mpc+volt_var_watt", "mpc+phase_balance")


def runs(name, root):
    """Expand residual_sac/run or sac/objective/run into architecture and seed paths."""
    if name.startswith("residual_sac/"):
        folder, pattern = root / "unbalance" / name, "seed_*/actor.pt"
    elif name.startswith("sac/"):
        _, objective, run = name.split("/")
        folder, pattern = root / objective / "sac" / run, "*/seed_*/actor.pt"
    else:
        return [name]
    paths = sorted(folder.glob(pattern))
    if not paths:
        raise FileNotFoundError(folder / pattern)
    return [f"{name}/{path.parent.relative_to(folder).as_posix()}" for path in paths]


def policy(name, case, bess, scaling):
    """Callable (measurements) -> (lanes, 3, 2) per-phase BESS power.

    "<base>+<rule>": the base controller sets the net power; the rule adds only its reactive power and
    its power moved between phases (its active power minus the phase mean), which need little energy.
    """
    if name.startswith("residual_sac/"):
        return sac_policy(case_folder(case.path) / "unbalance" / name / "actor.pt", residual_trainer)
    if name.startswith("sac/"):
        _, objective, path = name.split("/", 2)
        return sac_policy(case_folder(case.path) / objective / "sac" / path / "actor.pt", trainer)
    if "+" in name:
        base, extra = (policy(part, case, bess, scaling) for part in name.split("+"))
        def combined(m):
            command, rule = base(m), extra(m)
            command[..., 0] += rule[..., 0] - rule[..., 0].mean(axis=1, keepdims=True)
            command[..., 1] += rule[..., 1]
            return command
        return combined
    if name == "idle":
        return lambda m: np.zeros((len(m["index"]), 3, 2))
    if name in ("volt_var_watt", "phase_balance"):
        return lambda m: rules.volt_var_watt(m["voltage"], bess) if name == "volt_var_watt" else rules.phase_balance(m["load"], m["soc"], bess)
    if name == "peak_shaving":
        return lambda m: rules.peak_shaving(m["load"][..., 0].sum(axis=1), scaling.meter_s_kva, bess)
    if name in ("mpc", "mpc_perfect"):
        controller = EconomicMPC(case, bess, {}, perfect=name == "mpc_perfect")
        return lambda m: controller.act(m["index"], m["soc"], m["forecast"])
    objective = name.removeprefix("edge_")
    weights = Config.controller("mpc").grid["weights"]
    controller = EdgeMPC(case, bess, weights if objective == "all" else {objective: weights[objective]})
    def act(m):
        edge = controller.view.signals(m["obs"].voltage_pu, m["obs"].branches, local=True)
        return controller.act(m["index"], m["soc"], m["forecast"], edge, m["previous"])
    return act


def sac_policy(path, factory):
    """Use the trainer's deterministic actor and physical dispatch."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    specialist = factory(checkpoint["settings"])
    _, _, scopes = specialist.prepare()
    specialist.actor.load_state_dict(checkpoint["actor"])
    specialist.actor.eval()
    collector = None

    @torch.no_grad()
    def act(m):
        nonlocal collector
        obs = m["obs"]
        if collector is None:
            collector = specialist.COLLECTOR(specialist, len(obs.index), scopes)
        collector.encode(obs, obs.active, loads=m["forecast"][obs.active.numpy()])
        lanes = obs.active.nonzero().flatten()
        action = specialist.actor.deterministic_action(stack_states(collector._states(lanes.tolist()).values()))
        if factory is residual_trainer:
            act.base = collector.base.numpy()
        dispatch = collector.dispatch(lanes, action, obs)
        return dispatch[:, collector.target].numpy() * collector.env.base_kva
    if factory is residual_trainer:
        act.set_limits = specialist.mpc.set_limits
    return act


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
    commands: a list that receives the (lanes, 3, 2) command of each step (tools.evaluate_controller replays it)."""
    view, scaling = GridView(case, bess), ObservationScaling.from_case(case, bess["bus"])
    weights, parameters = wear_terms(config.degradation, bess, case.dt_h)
    node = node_scope(bess["bus"], (item.rsplit(".", 1)[0] for item in case.network.nodes))
    scope = {config.bess_id: {"devices": {"bess": [config.bess_id]}, "buses": node["buses"],
                              "weights": {"node_cost": 1.0} | weights, "parameters": node["parameters"] | parameters}}
    env = MicrogridEnv(case, num_envs=len(selected), device="cpu", dtype=torch.float64, controllers=scope)
    env.select_observation_branches([view.meter])
    demand = MeterForecast(case, bess, vars(config), len(selected))
    diagnostics = env.sim.diagnostics
    vuf_buses = [diagnostics.three_phase_buses.index(bus) for bus in node["buses"] if bus in diagnostics.three_phase_buses]
    bess_nodes = [case.network.nodes.index(f"{bess['bus']}.{phase}") for phase in (1, 2, 3)]
    act, dt, limit = policy(name, case, bess, scaling), case.dt_h, config.grid["vuf_max_pct"]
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
        rates = obs.rates
        obs, _, _, _, info = env.step(TensorAction(bess=bess_action), full_info=True)
        d, executed = info["diagnostics"], info["executed_bess"]
        power = -info["branches"].power_kva[:, view.meter, view.columns, 0].sum(1)
        demand.record(range(len(selected)), power.numpy(), executed.active_kw[:, view.target].sum(1).numpy())
        reward = info["rewards"]
        cost = reward["terms"][config.bess_id]["node_cost"] - reward["controllers"][config.bess_id]
        cost -= meter_reward(power, rates, dt)
        step = dispatch_step(base, command, executed.active_kw[:, view.target].numpy(),
                             executed.reactive_kvar[:, view.target].numpy(),
                             executed.inverter_loss_kw[:, view.target].numpy(), transfer_loss, dt)
        for key, value in step.items():
            dispatch[key] = dispatch.get(key, 0) + np.where(active[:, 0], value, 0)
        dispatch_max = np.where(active, np.maximum(dispatch_max, np.column_stack((step["deviation_kw"], step["construction_kw"]))),
                                dispatch_max)
        voltage = d["voltage_excess_pu"][:, view.nodes].numpy()
        vuf = d["vuf_pct"][:, vuf_buses].numpy()
        loading = d["branch_loading_frac"][:, view.meter, view.columns].numpy().max(axis=1)
        phases = np.hypot(executed.active_kw[:, view.target].numpy(), executed.reactive_kvar[:, view.target].numpy())
        spread = phases.max(axis=1) - phases.min(axis=1)  # apparent power difference between BESS phases (kVA)
        step = np.column_stack((cost.numpy(), voltage.sum(axis=1) * dt,
                                voltage.max(axis=1) > 0, (vuf - limit).clip(0).sum(axis=1) * dt, vuf.max(axis=1) > limit,
                                (loading - 1).clip(0) * dt, (loading > 1) * dt, spread > PHASE_SPREAD_KVA))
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
    config = Config.controller("mpc")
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
    w = config.grid["weights"]
    summary["combined_cost"] = (summary.cost + w["voltage"] * summary.voltage_excess_pu_h
                                + w["unbalance"] * summary.vuf_excess_pct_h + w["overload"] * summary.overload_frac_h)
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
