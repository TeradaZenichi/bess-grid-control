"""Local MPC with simulated busbar and transformer sensitivities, without a feeder estimator."""
from collections import deque
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from ..base import Config
from ..episodes import split_episodes
from ..common.meter import Meter
from ..objectives import Objectives
from ..common.forecast import forecast
from ..common.demand import node_load


SIDES = 8  # polygon sides for the norm of a complex signal
ANGLES = 2 * np.pi * np.arange(SIDES) / SIDES
OUTER = 1 / np.cos(np.pi / SIDES)
SEQUENCE = np.exp(2j * np.pi / 3) ** np.array([0, 2, 1])  # negative sequence: (Va + a^2 Vb + a Vc) / 3


class GridView(Meter):
    def signals(self, voltage, branches, local=False):
        """Online branches contain just the meter. Calibration supplies all branches."""
        three = torch.view_as_complex(voltage[:, self.nodes]).cpu().numpy()[:, None]
        magnitude = np.abs(three[:, 0])
        three = three * np.exp(-1j * np.angle(three[:, :1, :1]))
        negative = 100 * (three @ SEQUENCE) / np.abs(three @ SEQUENCE[[0, 2, 1]])
        meter = 0 if local else self.meter
        power = torch.view_as_complex(branches.power_kva[:, meter, self.columns]).cpu().numpy()
        loading = branches.current_amps[:, meter, self.columns].norm(dim=-1).cpu().numpy() / self.rating
        current = loading * np.exp(1j * (np.angle(three[:, 0]) - np.angle(power)))
        return magnitude, np.stack((negative.real, negative.imag), axis=-1), np.stack((current.real, current.imag), axis=-1)


def sensitivities(case, bess, view, settings):
    """Constant derivatives of the signals with respect to (p_a, p_b, p_c, q_a, q_b, q_c), per kW or kvar."""
    train = np.concatenate([np.arange(w["start_step"], w["end_step_exclusive"]) for w in split_episodes(case)[0]])
    samples = train[np.linspace(0, len(train) - 1, settings["sensitivity_samples"]).astype(int)]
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
                               view.signals(info["executed_voltage_pu"], info["branches"])):
            value = value.reshape(len(chunk), 6, 2, *value.shape[1:])
            derivative = (value[:, :, 0] - value[:, :, 1]) / (2 * delta)  # (samples, coordinate, ...)
            sums[name] = sums.get(name, 0) + np.moveaxis(derivative, 1, -1).sum(axis=0)
    return {name: value / len(samples) for name, value in sums.items()}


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


def plan(idle, buy, sell, energy, bess, dt, settings, model, weights, limits, cache=None):
    """Per-phase BESS (p, q) in kW and kvar for the first step of the horizon.

    idle: forecasts over the horizon (load (n,), magnitude (n, N), negative (n, B, 2), current (n, 3, 2)).
    weights: CHF per pu.h of voltage excess, per %.h of VUF above vuf_max_pct and per unit.h of meter overload.
    limits: Objectives.limits() (voltage band and vuf_max_pct); the meter loading limit is its rating.
    """
    n, wear = len(idle["load"]), settings["degradation"]
    if cache is None:
        cache = {}
    key = (n, tuple(sorted(weights.items())))
    if key not in cache:
        cache[key] = _matrices(n, bess, dt, model, weights)
    a_ub, a_eq, bounds, lay = cache[key]
    cost, steps = np.zeros(lay.size), np.arange(n)
    cycle, epsilon = wear["cycle_cost"] / 2 * dt, 1e-4 * dt
    for name in ("pp", "pn", "qp", "qn", "split"):
        cost[lay.column(name, steps[:, None], np.arange(3))] = epsilon
    if weights.get("economic", True):
        cost[lay.column("charge", steps)] = cycle * bess["eta_charge"]
        cost[lay.column("discharge", steps)] = cycle / bess["eta_discharge"]
        cost[lay.column("imported", steps)], cost[lay.column("exported", steps)] = buy * dt, -sell * dt
        cost[lay.column("excess", steps)] = wear["calendar_cost"] * dt
        cost[lay.column("stored", n - 1)] = -settings["terminal_price"]
    else:
        cost[lay.column("charge", steps)] = cost[lay.column("discharge", steps)] = epsilon
    b_eq = np.zeros(a_eq.shape[0])
    b_eq[1::3], b_eq[2] = idle["load"], energy
    b_ub = [np.full((n, 1), wear["calendar_soc"] * bess["e_cap_kwh"]), np.full((n, 3 * (SIDES + 2)), bess["s_max_kva"] / 3)]
    b_ub[1][:, SIDES::SIDES + 2] = b_ub[1][:, SIDES + 1::SIDES + 2] = 0  # tie-break rows
    if "over" in lay.width:
        cost[lay.start["under"]:lay.start["over"] + n * lay.width["over"]] = weights["voltage"] * dt
        b_ub.append(np.stack((limits["v_max_pu"] - idle["magnitude"], idle["magnitude"] - limits["v_min_pu"]), axis=-1).reshape(n, -1))
    for name, excess, weight, limit in (("negative", "vuf_excess", "unbalance", limits["vuf_max_pct"]),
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


class _MPC:
    """Batched receding-horizon policy: forecast the idle signals, solve the LP, apply the first step."""

    def __init__(self, case, bess, weights, *, perfect=False, settings=None):
        self.case, self.bess, self.weights, self.perfect = case, deepcopy(bess), weights, perfect
        config = Config.controller("mpc", settings)
        self.settings = vars(config)
        self.cache = {}
        self.idle = {"load": node_load(case, bess)} if perfect else {}
        self.prices = np.asarray(case.prices)
        self.weekdays = pd.DatetimeIndex(case.timestamps).tz_convert(self.settings["observation_timezone"]).day_of_week.to_numpy()
        self.limits = Objectives(config, case, self.bess).limits()

    def forecasts(self, t, load):
        n = round(self.settings["horizon_hours"] / self.case.dt_h)
        end = min(t + n, len(self.prices))
        return {"load": self.idle["load"][t:end] if self.perfect else load[:end - t]}


class LocalMPC(_MPC):
    """Forecast unloaded busbar and meter signals from each lane's pre-action history."""

    def __init__(self, case, bess, weights, *, settings=None):
        super().__init__(case, bess, weights, settings=settings)
        self.view = GridView(case, bess)
        self.model = sensitivities(case, bess, self.view, self.settings["grid"])
        self.history = {}
        self.day = round(24 / case.dt_h)

    def act(self, index, soc, loads, edge, previous):
        """Remove the previous BESS dispatch before forecasting."""
        s, result = self.settings, []
        actions = np.concatenate((previous[..., 0], previous[..., 1]), axis=1)
        for lane, (t, value, load) in enumerate(zip(index, soc, loads)):
            idle = self.forecasts(t, load)
            window = slice(t, t + len(idle["load"]))
            for name, signal in zip(("magnitude", "negative", "current"), edge):
                key = lane, name
                if key not in self.history or self.history[key][0] != t - 1:
                    self.history[key] = (t, deque(maxlen=s["history_days"] * self.day))
                history = self.history[key][1]
                history.append(signal[lane] - self.model[name] @ actions[lane])
                self.history[key] = (t, history)
                ahead = forecast(np.asarray(history), self.weekdays[t + 1:window.stop], s["forecast"],
                                 day=self.day, days=s["forecast_days"])
                idle[name] = np.concatenate((history[-1][None], ahead))
            result.append(plan(idle, self.prices[window, 0], self.prices[window, 1], value * self.bess["e_cap_kwh"],
                               self.bess, self.case.dt_h, s, self.model, self.weights, self.limits, self.cache))
        return np.array(result)
