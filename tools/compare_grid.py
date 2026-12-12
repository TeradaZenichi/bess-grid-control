"""Compare BESS baselines on cost and grid objectives in the Torch environment (exact power flow).

Windows: the held-out validation weeks of the training year (WINDOWS = "validation") or the
continuous test year (WINDOWS = "test"), each starting at the initial SoC and closed with the
terminal SoC settlement. Metrics at the BESS node (busbar and the feeders behind the transformer):
cost (node energy + degradation + settlement), voltage outside the case limits, VUF above
vuf_max_pct, transformer meter loading above its rating, and the share of time the BESS phases
differ by more than PHASE_SPREAD_KVA.
Results: results/<case>/grid/comparisons/<timestamp>_<windows>/windows.csv and summary.csv.
Run: python -m tools.compare_grid (all CONTROLLERS), or main([...]) for a subset in parallel.
"""
from datetime import datetime, timezone
import sys

import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction, load_case

from controllers import rules
from controllers.base import Config, case_folder, node_scope, wear_terms
from controllers.episodes import split_episodes
from controllers.mpc.grid import EdgeMPC, GridMPC, GridView
from controllers.mpc.node_cost import plan
from controllers.normalization import ObservationScaling
from controllers.sac import trainer
from controllers.sac.torch_collection import TorchCollector, stack_states
from controllers.sac.train import terminal_settlement


WINDOWS = "validation"
TEST_YEAR = 2024
OBJECTIVES = ("voltage", "unbalance", "overload")
# Reported, not enforced: VDE-AR-N 4105 limits the apparent power difference between phases of a
# German LV installation to 4.6 kVA (a local rule; discussed in the results).
PHASE_SPREAD_KVA = 4.6
CONTROLLERS = ("idle", "mpc", "mpc_perfect", "volt_var_watt", "phase_balance", "peak_shaving",
               *(f"grid_{name}{suffix}" for name in (*OBJECTIVES, "all") for suffix in ("", "_perfect")),
               *(f"edge_{name}" for name in (*OBJECTIVES, "all")), "mpc+volt_var_watt", "mpc+phase_balance")


class EconomicMPC(GridMPC):
    """The node-cost MPC (controllers.mpc.node_cost.plan), balanced over the phases."""

    def act(self, index, soc):
        result = []
        for t, value in zip(index, soc):
            idle = self.forecasts(int(t))
            window = slice(int(t), int(t) + len(idle["load"]))
            power = plan(idle["load"], self.prices[window, 0], self.prices[window, 1], value * self.bess["e_cap_kwh"],
                         self.bess, self.case.dt_h, self.settings["terminal_price"], self.settings["degradation"])[0]
            result.append([[power / 3, 0.0]] * 3)
        return np.array(result)


def policy(name, case, bess, scaling):
    """Callable (measurements) -> (lanes, 3, 2) per-phase BESS power.

    "<base>+<rule>": the base controller sets the net power; the rule adds only its reactive power and
    its power moved between phases (its active power minus the phase mean), which need little energy.
    """
    if name.startswith("sac/"):  # sac/<objective>/<run>: the seed_42 MLP checkpoint of that SAC run
        return sac_policy(case_folder(case.path) / name.split("/")[1] / "sac" / name.split("/")[2] / "mlp/seed_42/actor.pt",
                          case, bess)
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
    perfect = name.endswith("_perfect")
    if name.startswith("mpc"):
        controller = EconomicMPC(case, bess, {}, perfect=perfect)
    else:  # grid_<objective>[_perfect] sees the interior of the node, edge_<objective> only its edge
        kind, objective = name.removesuffix("_perfect").split("_", 1)
        weights = Config.controller("mpc").grid["weights"]
        weights = weights if objective == "all" else {objective: weights[objective]}
        if kind == "edge":
            controller = EdgeMPC(case, bess, weights)
            return lambda m: controller.act(m["index"], m["soc"], m["edge"], m["last"], m["previous"])
        controller = GridMPC(case, bess, weights, perfect=perfect)
    return lambda m: controller.act(m["index"], m["soc"])


def sac_policy(path, case, bess):
    """A trained SAC actor fed with the environment observation, as in its validation (deterministic). A residual
    actor corrects the economic MPC run on the actual SoC (in training: its schedule replayed on the node load)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    specialist = trainer(checkpoint["settings"])
    _, _, scopes = specialist.prepare()
    specialist.actor.load_state_dict(checkpoint["actor"])
    specialist.actor.eval()
    state, mpc = {}, EconomicMPC(case, bess, {}) if specialist.RESIDUAL else None

    @torch.no_grad()
    def act(m):
        if not state:
            state["collector"] = TorchCollector(specialist, len(m["index"]), scopes)
        collector, obs = state["collector"], m["obs"]
        if mpc is not None:  # the MPC power of this step, observed by the actor
            collector.base[torch.as_tensor(m["index"])] = torch.as_tensor(mpc.act(m["index"], m["soc"])[..., 0].sum(axis=1))
        collector.encode(obs, obs.active, clear=len(state) == 1)
        state["started"] = True
        lanes = range(len(m["index"]))
        action = specialist.actor.deterministic_action(stack_states(collector._states(lanes).values()))
        if mpc is not None:
            return collector.correct(action, torch.as_tensor(m["index"])).numpy() * collector.env.base_kva
        action = action.numpy()
        if action.shape[1] == 1:  # total active power, split over the phases
            power = action[:, 0] * specialist.actions.rating / 3
            return np.stack((np.repeat(power[:, None], 3, axis=1), np.zeros((len(power), 3))), axis=-1)
        values = specialist.actions.low + (action + 1) * (specialist.actions.high - specialist.actions.low) / 2
        return values.reshape(len(values), 2, 3).transpose(0, 2, 1) * specialist.scaling.s_base_kva
    return act


def windows(case, config):
    if WINDOWS == "validation":
        return split_episodes(case)[1]
    times = pd.DatetimeIndex(case.timestamps).tz_convert(config.observation_timezone)
    steps = np.flatnonzero(times.year == TEST_YEAR)
    return [{"month": 0, "start_step": int(steps[0]), "episode_steps": len(steps)}]


def evaluate(name, case, config, bess, selected):
    """Closed-loop run of one controller on all windows (one lane each); one row of metrics per window."""
    view, scaling = GridView(case, bess), ObservationScaling.from_case(case, bess["bus"])
    weights, parameters = wear_terms(config.degradation, bess, case.dt_h)
    node = node_scope(bess["bus"], (item.rsplit(".", 1)[0] for item in case.network.nodes))
    scope = {config.bess_id: {"devices": {"bess": [config.bess_id]}, "buses": node["buses"],
                              "weights": {"node_cost": 1.0} | weights, "parameters": node["parameters"] | parameters}}
    env = MicrogridEnv(case, num_envs=len(selected), device="cpu", dtype=torch.float64, controllers=scope)
    env.select_observation_branches([view.meter])
    diagnostics = env.sim.diagnostics
    vuf_buses = [diagnostics.three_phase_buses.index(bus) for bus in node["buses"] if bus in diagnostics.three_phase_buses]
    bess_nodes = [case.network.nodes.index(f"{bess['bus']}.{phase}") for phase in (1, 2, 3)]
    act, dt, limit = policy(name, case, bess, scaling), case.dt_h, config.grid["vuf_max_pct"]
    obs, _ = env.reset(start_step=[w["start_step"] for w in selected], episode_steps=[w["episode_steps"] for w in selected])
    sums, peaks, soc, last = np.zeros((len(selected), 8)), np.zeros((len(selected), 2)), np.zeros(len(selected)), None
    while obs.active.any():
        previous = obs.previous_bess_pu[:, view.target].numpy() * env.base_kva  # (lanes, 3, 2), q + injected
        meter = -obs.branches.power_kva[:, 0, view.columns].numpy()  # node import per phase (kW, kvar)
        measurements = {"obs": obs, "index": obs.index.numpy(), "soc": obs.bess_soc[:, view.target].numpy(),
                        "voltage": obs.voltage_pu[:, bess_nodes].norm(dim=-1).numpy(),
                        "load": np.stack((meter[..., 0] - previous[..., 0], meter[..., 1] + previous[..., 1]), axis=-1),
                        "previous": previous,  # edge measured before acting, BESS effect included (EdgeMPC removes it)
                        "edge": view.signals(obs.voltage_pu, diagnostics.terminals(obs.voltage_pu).current_amps),
                        "last": last}  # edge over the previous interval
        dispatch = env.zero_bess.clone()
        dispatch[:, view.target] = torch.as_tensor(act(measurements), dtype=env.dtype) / env.base_kva
        active = obs.active.numpy()[:, None]
        obs, _, _, _, info = env.step(TensorAction(bess=dispatch), full_info=True)
        d, executed = info["diagnostics"], info["executed_bess"]
        last = view.signals(info["executed_voltage_pu"], info["branches"].current_amps)
        voltage = d["voltage_excess_pu"][:, view.nodes].numpy()
        vuf = d["vuf_pct"][:, vuf_buses].numpy()
        loading = d["branch_loading_frac"][:, view.meter, view.columns].numpy().max(axis=1)
        phases = np.hypot(executed.active_kw[:, view.target].numpy(), executed.reactive_kvar[:, view.target].numpy())
        spread = phases.max(axis=1) - phases.min(axis=1)  # apparent power difference between BESS phases (kVA)
        step = np.column_stack((-info["rewards"]["controllers"][config.bess_id].numpy(), voltage.sum(axis=1) * dt,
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
                     "soc_final": soc[lane]})
    return rows


def main(names=CONTROLLERS):
    config = Config.controller("mpc")
    case = load_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    selected = windows(case, config)
    frame = pd.concat([pd.DataFrame(evaluate(name, case, config, bess, selected)) for name in names])
    summary = frame.groupby("controller", sort=False).agg(
        cost=("cost", "sum"), voltage_excess_pu_h=("voltage_excess_pu_h", "sum"), vuf_excess_pct_h=("vuf_excess_pct_h", "sum"),
        overload_frac_h=("overload_frac_h", "sum"), overload_hours=("overload_hours", "sum"), loading_max=("loading_max", "max"),
        phase_spread_max_kva=("phase_spread_max_kva", "max"))
    weights = frame["steps"] / frame.groupby("controller")["steps"].transform("sum")
    for column in ("voltage_time_pct", "vuf_time_pct", "phase_spread_time_pct"):
        summary[column] = (frame[column] * weights).groupby(frame["controller"], sort=False).sum()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output = case_folder(config.case_path) / "grid" / "comparisons" / f"{stamp}_{WINDOWS}_{'_'.join(names).replace('/', '-') if len(names) < 3 else 'all'}"
    output.mkdir(parents=True)
    frame.to_csv(output / "windows.csv", index=False)
    summary.to_csv(output / "summary.csv")
    print(summary.round(3).to_string())
    print(f"results in {output}")


if __name__ == "__main__":
    main(tuple(sys.argv[1:]) or CONTROLLERS)
