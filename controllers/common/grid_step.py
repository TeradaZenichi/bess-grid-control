"""Differentiable three-phase power flow for policy updates."""
import numpy as np
import torch

from ..base import cache_folder
from .demand import idle_run

GRADIENT_ITERATIONS = 4  # differentiable fixed-point steps after convergence


def ev_table(case):
    """EV power of every step (kW, kvar): it does not depend on the battery."""
    path = cache_folder(case.path) / "posnatal_ev.npz"
    if not path.exists():
        np.savez(path, **idle_run(case, lambda env, before, info: {"ev": info["executed_evse"].power_kva.numpy()}))
    return np.load(path)["ev"]


class GridStep:
    """Penalties (CHF) of one step for a batch of times and battery commands, with gradients to the commands."""

    def __init__(self, env, target, meter, columns, buses, weights, limits, ev):
        self.env, self.target, self.meter, self.columns = env, target, meter, columns
        self.weights, self.limits, self.ev = weights, limits, torch.as_tensor(ev, device=env.device, dtype=env.dtype)
        nodes = [name.rsplit(".", 1) for name in env.case.network.nodes]
        self.nodes = [i for i, (bus, phase) in enumerate(nodes) if bus in buses and phase in "123"]
        self.vuf = [i for i, bus in enumerate(env.sim.diagnostics.three_phase_buses) if bus in buses]
        self.view = env.sim.diagnostics.terminal_view([meter])

    def voltage(self, index, command):
        env, sim = self.env, self.env.sim
        bess = env.zero_bess.new_zeros((len(index), *env.zero_bess.shape[1:]))
        bess[:, self.target] = command
        available = env.pv_available[index]
        point = sim.pv.operating_point(available, torch.zeros_like(available), available, torch.ones_like(available))
        power = bess[:, sim.bess_leg_devices, sim.bess_leg_phases]
        pv = torch.stack((point.net_injection_kw, point.reactive_kvar), dim=-1)[:, sim.pv_slots] * sim.pv_fractions[:, None]
        ev = self.ev[index][:, sim.ev_legs] * sim.ev_fractions
        flip = power.new_tensor((-1., 1.))
        power = torch.cat((env.loads[index], power * flip, pv, ev * flip), dim=1)
        solver = sim.solver
        with torch.no_grad():
            voltage = solver.solve(power).voltage_pu[:, solver.load]
        power = power / env.base_kva
        for _ in range(GRADIENT_ITERATIONS):
            voltage = solver._no_load + solver._z(solver._current(solver._assemble(voltage), power)[0][:, solver.load])
        return solver._assemble(voltage)[:, :-1]

    def terms(self, index, command, meter=False):
        """Raw voltage (pu.h), unbalance (%.h) and overload (h) of each row, and the T4 import (kW) if asked."""
        voltage, diagnostics, dt = self.voltage(index, command), self.env.sim.diagnostics, self.env.dt
        v = voltage[:, self.nodes].norm(dim=-1)
        v_min, v_max, vuf_max = self.limits
        branch = self.view(voltage)
        loading = branch.current_amps[:, 0, self.columns].norm(dim=-1) / diagnostics.ratings[self.meter, self.columns]
        result = {"voltage": ((v_min - v).relu() + (v - v_max).relu()).sum(1) * dt,
                "unbalance": (diagnostics.voltage_unbalance_pct(voltage)[:, self.vuf] - vuf_max).relu().sum(1) * dt,
                "branch_overload": (loading - 1).relu().sum(1) * dt}
        return (result, -branch.power_kva[:, 0, self.columns, 0].sum(1)) if meter else result

    def cost(self, index, command):
        return sum(self.weights[name] * value for name, value in self.terms(index, command).items() if name in self.weights)
