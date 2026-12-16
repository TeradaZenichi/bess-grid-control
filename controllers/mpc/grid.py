"""Grid-aware MPC: the node-cost LP plus voltage, unbalance and transformer limits.

The power flow is linearized around the idle-battery operating point with constant sensitivities
(central differences of the Torch power flow averaged over sample times of the training year;
Bolognani & Dorfler 2015, Bernstein et al. 2018). The idle signals (node load, node voltage
magnitudes, negative-sequence voltage, transformer currents) come from one idle run of the Torch
environment, cached like the node load; the MPC forecasts them from their own past (similar days).
Norms of complex signals use an outer polygon (|z| <= t / cos(pi / SIDES)), so limits stay convex.
EdgeMPC measures only the edge of the node (busbar and transformer meter) and estimates the interior
(house voltages, feeder negative sequence) with an MLP fitted on the training windows.
BESS coordinates per phase: p (kW, + charge) and q (kvar, + injected), as in the environment.
"""
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..base import Config, cache_folder, node_scope
from ..episodes import split_episodes
from ..normalization import ObservationScaling
from ..sac.observation import calendar_features
from .forecast import forecast
from .node_cost import PowerLimits, plan as node_plan
from .replay import LANES, current_load, measured_load, node_load, past


SIDES = 8  # polygon sides for the norm of a complex signal
ANGLES = 2 * np.pi * np.arange(SIDES) / SIDES
OUTER = 1 / np.cos(np.pi / SIDES)
SEQUENCE = np.exp(2j * np.pi / 3) ** np.array([0, 2, 1])  # negative sequence: (Va + a^2 Vb + a Vc) / 3
EDGE_LAGS = (1, 2, 5)  # past intervals of the edge measurements given to the estimator
EDGE_HIDDEN, EDGE_EPOCHS = 128, 60  # estimator MLP: two hidden layers, Adam 1e-3, batch 256


class GridView:
    """Node voltages, three-phase node buses and the transformer LV phases of the BESS node."""

    def __init__(self, case, bess):
        network = case.network
        buses = node_scope(bess["bus"], (node.rsplit(".", 1)[0] for node in network.nodes))["buses"]
        self.nodes = [index for index, node in enumerate(network.nodes)
                      if node.rsplit(".", 1)[0] in buses and node.rsplit(".", 1)[1] in "123"]
        self.phases = [[network.nodes.index(f"{bus}.{phase}") for phase in (1, 2, 3)] for bus in buses
                       if all(f"{bus}.{phase}" in network.nodes for phase in (1, 2, 3))]
        scaling = ObservationScaling.from_case(case, bess["bus"])
        self.meter = next(index for index, item in enumerate(network.elements)
                          if item.name.lower() == scaling.meter_element.lower())
        element = network.elements[self.meter]
        positions = range((scaling.meter_terminal - 1) * element.conductors, scaling.meter_terminal * element.conductors)
        by_node = {element.nodes[position]: position for position in positions}
        self.columns = [by_node[network.nodes.index(f"{bess['bus']}.{phase}")] for phase in (1, 2, 3)]
        self.rating = np.array([element.normal_amps[scaling.meter_terminal - 1]] * 3)
        self.target = next(index for index, item in enumerate(case.bess) if item.id == bess["id"])
        self.busbar = np.array([network.nodes[i].rsplit(".", 1)[0] == bess["bus"] for i in self.nodes])  # edge nodes

    def signals(self, voltage, currents):
        """Voltage magnitudes (pu), negative sequence (% of the positive one) and meter currents (/ rating)."""
        phasor = torch.complex(*voltage.unbind(dim=-1)).cpu().numpy()
        magnitude = np.abs(phasor[:, self.nodes])
        three = phasor[:, self.phases]
        negative = 100 * (three @ SEQUENCE) / np.abs(three @ SEQUENCE[[0, 2, 1]])
        current = torch.complex(*currents[:, self.meter, self.columns].unbind(dim=-1)).cpu().numpy() / self.rating
        return magnitude, np.stack((negative.real, negative.imag), axis=-1), np.stack((current.real, current.imag), axis=-1)


def idle_signals(case, bess, view, *, measured=False):
    """Idle-battery signals at every step (cached): magnitude (T, N), negative (T, B, 2), current (T, 3, 2).

    measured: the measurement at the start of each step instead, what a controller observes before
    acting (new loads, devices still at their previous operating point).
    """
    path = cache_folder(case.path) / f"grid_idle{'_measured' * measured}_{bess['id']}.npz"
    if path.exists():
        return dict(np.load(path))
    env = MicrogridEnv(case, num_envs=LANES, device="cpu", dtype=torch.float64)
    steps = len(case.timestamps)
    length = -(-steps // LANES)
    starts = [min(lane * length, steps - 1) for lane in range(LANES)]
    env.reset(start_step=starts, episode_steps=[min(length, steps - start) for start in starts])
    result = {}
    for k in range(length):
        obs = env.observe()
        before = view.signals(obs.voltage_pu, env.sim.diagnostics.terminals(obs.voltage_pu).current_amps)
        _, _, _, _, info = env.step(TensorAction(), full_info=True)
        values = before if measured else view.signals(info["executed_voltage_pu"], info["branches"].current_amps)
        for lane, start in enumerate(starts):
            if start + k < min(start + length, steps):
                for name, value in zip(("magnitude", "negative", "current"), values):
                    result.setdefault(name, np.zeros((steps, *value.shape[1:])))[start + k] = value[lane]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **result)
    return result


def sensitivities(case, bess, view, settings):
    """Constant derivatives of the signals with respect to (p_a, p_b, p_c, q_a, q_b, q_c), per kW or kvar."""
    train = np.concatenate([np.arange(w["start_step"], w["end_step_exclusive"]) for w in split_episodes(case)[0]])
    samples = train[np.linspace(0, len(train) - 1, settings["sensitivity_samples"]).astype(int)]
    path = cache_folder(case.path) / f"grid_sensitivity_train_{bess['id']}_{len(samples)}_{settings['sensitivity_kw']}.npz"
    if path.exists():
        return dict(np.load(path))
    delta, sums = settings["sensitivity_kw"], {}
    for chunk in np.array_split(samples, -(-len(samples) // 16)):
        env = MicrogridEnv(case, num_envs=12 * len(chunk), device="cpu", dtype=torch.float64)
        env.reset(start_step=np.repeat(chunk, 12).tolist(), episode_steps=1)
        dispatch = env.zero_bess.clone().view(len(chunk), 12, *env.zero_bess.shape[1:])
        for coordinate in range(6):
            for sign, row in ((1, 2 * coordinate), (-1, 2 * coordinate + 1)):
                dispatch[:, row, view.target, coordinate % 3, coordinate // 3] = sign * delta / env.base_kva
        _, _, _, _, info = env.step(TensorAction(bess=dispatch.reshape(env.zero_bess.shape)), full_info=True)
        for name, value in zip(("magnitude", "negative", "current"),
                               view.signals(info["executed_voltage_pu"], info["branches"].current_amps)):
            value = value.reshape(len(chunk), 6, 2, *value.shape[1:])
            derivative = (value[:, :, 0] - value[:, :, 1]) / (2 * delta)  # (samples, coordinate, ...)
            sums[name] = sums.get(name, 0) + np.moveaxis(derivative, 1, -1).sum(axis=0)
    result = {name: value / len(samples) for name, value in sums.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **result)
    return result


class Layout:
    """Column blocks of the LP: one block of `width` variables per step."""

    def __init__(self, n, blocks):
        self.n, self.start, self.width, size = n, {}, dict(blocks), 0
        for name, width in blocks:
            self.start[name], size = size, size + n * width
        self.size = size

    def column(self, name, k=0, j=0):
        return self.start[name] + np.asarray(k) * self.width[name] + j


def _matrices(n, bess, dt, model, weights):
    """Constant LP matrices for a horizon of n steps (rows of A_ub and A_eq, bounds and layout)."""
    voltage, unbalance, overload = (weights.get(name, 0) > 0 for name in ("voltage", "unbalance", "overload"))
    nodes, buses = model["magnitude"].shape[0], model["negative"].shape[0]
    blocks = [("pp", 3), ("pn", 3), ("qp", 3), ("qn", 3), ("split", 3), ("charge", 1), ("discharge", 1),
              ("imported", 1), ("exported", 1), ("stored", 1), ("excess", 1)]
    blocks += [("under", nodes), ("over", nodes)] * voltage + [("vuf", buses), ("vuf_excess", buses)] * unbalance
    blocks += [("amps", 3), ("overload", 3)] * overload
    lay = Layout(n, blocks)
    eq, ub = ([], [], []), ([], [], [])

    def add(matrix, row, columns, values):
        matrix[0].extend([row] * len(columns)), matrix[1].extend(columns), matrix[2].extend(values)

    def u(k):  # columns and signs of the six BESS coordinates (p_a, p_b, p_c, q_a, q_b, q_c)
        return [(lay.column(pos, k, j % 3), sign) for j in range(6)
                for pos, sign in (((("pp", 1), ("pn", -1)) if j < 3 else (("qp", 1), ("qn", -1))))]

    def linear(matrix, row, k, gains, extra=()):
        columns, values = [], []
        for j, g in enumerate(gains):
            for column, sign in u(k)[2 * j:2 * j + 2]:
                columns.append(column), values.append(sign * g)
        for column, value in extra:
            columns.append(column), values.append(value)
        add(matrix, row, columns, values)

    rows_eq = rows_ub = 0
    s_phase = bess["s_max_kva"] / 3
    for k in range(n):
        # Total active power = charge - discharge; node balance; stored energy.
        add(eq, rows_eq, [lay.column(p, k, j) for p in ("pp", "pn") for j in range(3)]
            + [lay.column("charge", k), lay.column("discharge", k)], [1] * 3 + [-1] * 3 + [-1, 1])
        add(eq, rows_eq + 1, [lay.column(name, k) for name in ("imported", "exported", "charge", "discharge")], [1, -1, -1, 1])
        # Inverter losses drawn from the cells, as in the environment: power moved between phases,
        # sum(|p_j|) - |P|, pays two conversions; the reactive loss q_loss (|q_j| / rating)^2 per phase
        # is bounded by its chord q_loss |q_j| / rating (exact at 0 and at the rating, never below).
        transfer = (1 - bess.get("inverter_efficiency", 1.0)) * dt
        reactive = bess["q_loss_rated_kw"] / 3 / s_phase * dt
        add(eq, rows_eq + 2, [lay.column("stored", k), lay.column("charge", k), lay.column("discharge", k)]
            + [lay.column(p, k, j) for p in ("pp", "pn", "qp", "qn") for j in range(3)] + ([lay.column("stored", k - 1)] if k else []),
            [1, -bess["eta_charge"] * dt - transfer, dt / bess["eta_discharge"] - transfer] + [transfer] * 6 + [reactive] * 6
            + [-1] * (k > 0))
        rows_eq += 3
        add(ub, rows_ub, [lay.column("stored", k), lay.column("excess", k)], [1, -1])  # calendar wear
        rows_ub += 1
        for j in range(3):
            p = [(lay.column("pp", k, j), 1), (lay.column("pn", k, j), -1)]
            q = [(lay.column("qp", k, j), 1), (lay.column("qn", k, j), -1)]
            for angle in ANGLES:  # inverter capability, inner polygon
                add(ub, rows_ub, [c for c, _ in p + q], [s * np.cos(angle) for _, s in p] + [s * np.sin(angle) for _, s in q])
                rows_ub += 1
            # Tie-break: split >= |p_j - P / 3|, so the phases stay balanced unless a limit needs otherwise.
            others = [(lay.column(pos, k, i), sign / 3) for i in range(3) for pos, sign in (("pp", 1), ("pn", -1))]
            for direction in (1, -1):
                add(ub, rows_ub, [c for c, _ in p + others] + [lay.column("split", k, j)],
                    [direction * s for _, s in p] + [-direction * s for _, s in others] + [-1])
                rows_ub += 1
        if voltage:
            for i in range(nodes):
                linear(ub, rows_ub, k, model["magnitude"][i], [(lay.column("over", k, i), -1)])
                linear(ub, rows_ub + 1, k, -model["magnitude"][i], [(lay.column("under", k, i), -1)])
                rows_ub += 2
        for name, norm, excess, count in (("negative", "vuf", "vuf_excess", buses), ("current", "amps", "overload", 3)):
            if not (unbalance if name == "negative" else overload):
                continue
            for b in range(count):
                for angle in ANGLES:
                    gains = np.cos(angle) * model[name][b, 0] + np.sin(angle) * model[name][b, 1]
                    linear(ub, rows_ub, k, gains, [(lay.column(norm, k, b), -1)])
                    rows_ub += 1
                add(ub, rows_ub, [lay.column(norm, k, b), lay.column(excess, k, b)], [OUTER, -1])
                rows_ub += 1
    bounds = np.zeros((lay.size, 2))
    bounds[:, 1] = np.inf
    for name, high in (("pp", s_phase), ("pn", s_phase), ("qp", s_phase), ("qn", s_phase),
                       ("charge", bess["p_charge_max_kw"]), ("discharge", bess["p_discharge_max_kw"])):
        bounds[lay.start[name]:lay.start[name] + n * lay.width[name], 1] = high
    stored = slice(lay.start["stored"], lay.start["stored"] + n)
    bounds[stored] = bess["soc_min_frac"] * bess["e_cap_kwh"], bess["soc_max_frac"] * bess["e_cap_kwh"]
    to_csr = lambda m, rows: coo_matrix((m[2], (m[0], m[1])), shape=(rows, lay.size)).tocsr()
    return to_csr(ub, rows_ub), to_csr(eq, rows_eq), bounds, lay


def plan(idle, buy, sell, energy, bess, dt, settings, model, weights, limits, cache={}):
    """Per-phase BESS (p, q) in kW and kvar for the first step of the horizon.

    idle: forecasts over the horizon (load (n,), magnitude (n, N), negative (n, B, 2), current (n, 3, 2)).
    weights: CHF per pu.h of voltage excess, per %.h of VUF above vuf_max_pct and per unit.h of meter overload.
    """
    n, wear = len(idle["load"]), settings["degradation"]
    key = (n, tuple(sorted(weights.items())))
    if key not in cache:
        cache[key] = _matrices(n, bess, dt, model, weights)
    a_ub, a_eq, bounds, lay = cache[key]
    cost, steps = np.zeros(lay.size), np.arange(n)
    cycle, epsilon = wear["cycle_cost"] / 2 * dt, 1e-4 * dt
    for name in ("pp", "pn", "qp", "qn", "split"):
        cost[lay.column(name, steps[:, None], np.arange(3))] = epsilon
    cost[lay.column("charge", steps)] = cycle * bess["eta_charge"]
    cost[lay.column("discharge", steps)] = cycle / bess["eta_discharge"]
    cost[lay.column("imported", steps)], cost[lay.column("exported", steps)] = buy * dt, -sell * dt
    cost[lay.column("excess", steps)] = wear["calendar_cost"] * dt
    cost[lay.column("stored", n - 1)] = -settings["terminal_price"]
    b_eq = np.zeros(a_eq.shape[0])
    b_eq[1::3], b_eq[2] = idle["load"], energy
    b_ub = [np.full((n, 1), wear["calendar_soc"] * bess["e_cap_kwh"]), np.full((n, 3 * (SIDES + 2)), bess["s_max_kva"] / 3)]
    b_ub[1][:, SIDES::SIDES + 2] = b_ub[1][:, SIDES + 1::SIDES + 2] = 0  # tie-break rows
    if "over" in lay.width:
        cost[lay.start["under"]:lay.start["over"] + n * lay.width["over"]] = weights["voltage"] * dt
        b_ub.append(np.stack((limits["v_max_pu"] - idle["magnitude"], idle["magnitude"] - limits["v_min_pu"]), axis=-1).reshape(n, -1))
    for name, excess, weight, limit in (("negative", "vuf_excess", "unbalance", settings["grid"]["vuf_max_pct"]),
                                        ("current", "overload", "overload", 1.0)):
        if excess in lay.width:
            cost[lay.start[excess]:lay.start[excess] + n * lay.width[excess]] = weights[weight] * dt
            z = idle[name]  # (n, count, 2)
            rotated = -(np.cos(ANGLES) * z[..., :1] + np.sin(ANGLES) * z[..., 1:])  # (n, count, SIDES)
            b_ub.append(np.concatenate((rotated, np.full((*z.shape[:2], 1), limit)), axis=-1).reshape(n, -1))
    x = linprog(cost, A_ub=a_ub, b_ub=np.concatenate(b_ub, axis=1).ravel(), A_eq=a_eq, b_eq=b_eq,
                bounds=bounds, method="highs-ds").x  # dual simplex: ~2x faster here than the default
    p = x[lay.column("pp", 0, np.arange(3))] - x[lay.column("pn", 0, np.arange(3))]
    q = x[lay.column("qp", 0, np.arange(3))] - x[lay.column("qn", 0, np.arange(3))]
    return np.stack((p, q), axis=-1)


class GridMPC:
    """Batched receding-horizon policy: forecast the idle signals, solve the LP, apply the first step."""

    def __init__(self, case, bess, weights, *, perfect=False, settings=None):
        self.case, self.bess, self.weights, self.perfect = case, deepcopy(bess), weights, perfect
        self.settings = vars(Config.controller("mpc", settings))
        self.view = GridView(case, bess)
        self.idle = idle_signals(case, bess, self.view) | {"load": node_load(case, bess)}
        self.model = sensitivities(case, bess, self.view, self.settings["grid"])
        self.prices = np.asarray(case.prices)
        self.weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(self.settings["observation_timezone"]).day_of_week.to_numpy()
        self.limits = case.config["voltage_limits"]
        self.current = current_load(case, bess, self.settings["observation_timezone"])  # node load of the step
        # Measurements before the first step of the series: the only history at t = 0.
        self.first = {name: value[0] for name, value in idle_signals(case, bess, self.view, measured=True).items()}
        self.first["load"] = measured_load(case, bess)[0]

    known = ()  # signals whose value over the current step the controller already has (EdgeMPC: its estimates)
    # The node load of the current step is estimated by `current_load`, from the same information as the SAC.

    def forecasts(self, t):
        """Idle signals over the horizon: forecast from the past intervals (the current step included) unless known.
        At t = 0 the history is the measurement before the step (`past`)."""
        s, day = self.settings, round(24 / self.case.dt_h)
        window = slice(t, min(t + s["horizon_hours"] * day // 24, len(self.idle["load"])))
        if self.perfect:
            return {name: value[window] for name, value in self.idle.items()}
        result = {}
        for name, value in self.idle.items():
            known = name in self.known
            history = past(value, t, s["history_days"] * day, self.first[name])
            ahead = forecast(history, self.weekdays[t + known:window.stop], s["forecast"], day=day, days=s["forecast_days"])
            result[name] = np.concatenate((value[t:t + 1], ahead)) if known else ahead
        result["load"][0] = self.current[t]
        return result

    def act(self, index, soc):
        """(lanes, 3, 2) BESS power per phase for the decision steps `index` and SoC `soc` of each lane."""
        dt, result = self.case.dt_h, []
        for t, value in zip(index, soc):
            idle = self.forecasts(int(t))
            window = slice(int(t), int(t) + len(idle["load"]))
            result.append(plan(idle, self.prices[window, 0], self.prices[window, 1], value * self.bess["e_cap_kwh"],
                               self.bess, dt, self.settings, self.model, self.weights, self.limits))
        return np.array(result)


class EconomicMPC(PowerLimits, GridMPC):
    """The node-cost MPC (node_cost.plan), balanced over the phases."""

    def act(self, index, soc):
        result = []
        for t, value in zip(index, soc):
            idle = self.forecasts(int(t))
            window = slice(int(t), int(t) + len(idle["load"]))
            power = node_plan(idle["load"], self.prices[window, 0], self.prices[window, 1], value * self.bess["e_cap_kwh"],
                              self.bess, self.case.dt_h, self.settings["terminal_price"], self.settings["degradation"],
                              self.horizon_limits(self.case.timestamps[window]))[0]
            result.append([[power / 3, 0.0]] * 3)
        return np.array(result)



class EdgeEstimator:
    """Idle signals of a step (all nodes, negative sequence, meter currents) from what the edge shows before it.

    Edge (busbar voltage magnitudes and negative sequence, meter currents, own effect removed) measured
    at the start of the step and over the intervals EDGE_LAGS before, plus the calendar: what a
    controller knows when it decides. The edge over the step itself is not known yet. One MLP for all
    signals, fitted on the training windows of the case with the idle battery (weights cached).
    """

    def __init__(self, case, bess, view, idle, measured, timezone_name):
        self.busbar, self.calendar = view.busbar, calendar_features(case.timestamps, timezone_name)
        path = cache_folder(case.path) / f"grid_edge_estimator_{bess['id']}.pt"
        x = self.features(measured, idle, np.arange(len(idle["magnitude"])))
        y = np.column_stack([idle[name].reshape(len(x), -1) for name in ("magnitude", "negative", "current")])
        self.net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], EDGE_HIDDEN), torch.nn.ReLU(),
                                       torch.nn.Linear(EDGE_HIDDEN, EDGE_HIDDEN), torch.nn.ReLU(),
                                       torch.nn.Linear(EDGE_HIDDEN, y.shape[1]))
        if path.exists():
            saved = torch.load(path, weights_only=False)
            self.net.load_state_dict(saved["net"])
            self.x_mean, self.x_std, self.y_mean, self.y_std = saved["scales"]
            return
        train = torch.as_tensor(np.concatenate([np.arange(w["start_step"], w["end_step_exclusive"])
                                                for w in split_episodes(case)[0]]))
        (self.x_mean, self.x_std), (self.y_mean, self.y_std) = ((a[train].mean(0), a[train].std(0) + 1e-9) for a in (x, y))
        inputs = torch.tensor((x - self.x_mean) / self.x_std, dtype=torch.float32)
        targets = torch.tensor((y - self.y_mean) / self.y_std, dtype=torch.float32)
        torch.manual_seed(0)
        self.net.apply(lambda m: m.reset_parameters() if isinstance(m, torch.nn.Linear) else None)
        optimizer = torch.optim.Adam(self.net.parameters(), 1e-3)
        for _ in range(EDGE_EPOCHS):
            for batch in train[torch.randperm(len(train))].split(256):
                loss = (self.net(inputs[batch]) - targets[batch]).square().mean()
                optimizer.zero_grad(), loss.backward(), optimizer.step()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"net": self.net.state_dict(), "scales": (self.x_mean, self.x_std, self.y_mean, self.y_std)}, path)

    def electrical(self, signals, steps):
        return np.column_stack((signals["magnitude"][steps][:, self.busbar], signals["negative"][steps, 0],
                                signals["current"][steps].reshape(len(steps), -1)))

    def features(self, measured, last, steps):
        """measured: edge at the start of each step; last: edge over each step (only past steps are used; before
        the series, the edge measured at its start)."""
        start = self.electrical(measured, np.zeros_like(steps))
        return np.column_stack((self.electrical(measured, steps), self.calendar[steps],
                                *(np.where((steps < lag)[:, None], start, self.electrical(last, np.maximum(steps - lag, 0)))
                                  for lag in EDGE_LAGS)))

    def fill(self, idle, measured, last, steps):
        """Write the estimated idle signals of `steps` into `idle` (in place)."""
        with torch.no_grad():
            x = torch.tensor((self.features(measured, last, steps) - self.x_mean) / self.x_std, dtype=torch.float32)
            estimate = self.net(x).numpy() * self.y_std + self.y_mean
        for name in ("magnitude", "negative", "current"):
            size = idle[name][0].size
            idle[name][steps], estimate = estimate[:, :size].reshape(len(steps), *idle[name].shape[1:]), estimate[:, size:]


class EdgeMPC(GridMPC):
    """Grid MPC that measures only the edge of the node (busbar and transformer meter).

    When it decides, it knows the edge at the start of the step (as the SAC) and over the past
    intervals; it removes its own effect from both with the constant sensitivities and the command it
    held, stores them as history and estimates the idle signals of the step (interior included) with
    EdgeEstimator. History before the window start is the idle run (the controller is assumed to have
    run before). The node load needs no correction: the meter import minus the BESS power is exact.
    """

    known = ("magnitude", "negative", "current")

    def __init__(self, case, bess, weights, *, settings=None):
        super().__init__(case, bess, weights, settings=settings)
        self.measured = idle_signals(case, bess, self.view, measured=True)
        self.last = {name: value.copy() for name, value in self.idle.items()}  # edge over past intervals
        self.estimator = EdgeEstimator(case, bess, self.view, self.idle, self.measured, self.settings["observation_timezone"])
        self.idle = {name: value.copy() for name, value in self.idle.items()}
        self.estimator.fill(self.idle, self.measured, self.last, np.arange(len(self.idle["magnitude"])))

    def remove(self, signals, steps, edge, u):
        """Store the edge measurement `edge` at `steps` of `signals`, minus the effect of the BESS command u."""
        magnitude, negative, current = edge
        busbar = self.view.busbar
        signals["magnitude"][np.ix_(steps, busbar)] = magnitude[:, busbar] - u @ self.model["magnitude"][busbar].T
        signals["negative"][steps, 0] = negative[:, 0] - u @ self.model["negative"][0].T
        signals["current"][steps] = current - np.einsum("jkc,lc->ljk", self.model["current"], u)

    def act(self, index, soc, edge, last, previous):
        """edge: (magnitude (lanes, N), negative (lanes, B, 2), current (lanes, 3, 2)) at the start of the step;
        last: the same over the previous interval, or None at the start of a window; previous: (lanes, 3, 2)
        BESS command of the previous interval, still held (p kW + charge, q kvar + injected)."""
        u, steps = np.concatenate((previous[..., 0], previous[..., 1]), axis=1), np.asarray(index)
        self.remove(self.measured, steps, edge, u)
        if last is not None:
            self.remove(self.last, steps - 1, last, u)
        self.estimator.fill(self.idle, self.measured, self.last, steps)
        return super().act(index, soc)
