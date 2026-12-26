"""Policy gradient through the power flow of the simulator (no critic), for the one-step problems (gamma 0).

The replay keeps time, base power and SoC of each visited state; an update repeats that step with the current actor
and follows the exact gradient of its penalties. Simulator voltages enter only the loss, as in the reward of SAC."""
import numpy as np
import torch

from controllers.base import cache_folder
from controllers.common.demand import idle_run
from controllers.common.radial import radial, single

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
        self.weights, self.limits, self.ev = weights, limits, torch.as_tensor(ev, dtype=env.dtype)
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


class Analytic:
    """Replaces the TD3 update of the hold and residual agents."""

    REWARD_SIZE = 3  # time, base power (kW) and SoC of the state
    LOSSES = ("actor_loss",)

    def prepare(self):
        sizes = super().prepare()
        self.step_model, self.updates_done = None, 0
        return sizes

    def model(self):
        if self.step_model is None:
            c, o = self.collector, self.objectives
            self.step_model = GridStep(c.env, c.target, c.meter, c.columns, o.buses, self.objective(),
                                       (o.v_min, o.v_max, o.vuf_max), ev_table(self.case))
            self.battery = single(c.env.bess, c.target)
            self.loss_price = getattr(self, "energy_price", 0.) + self.objective().get("throughput", 0.)
        return self.step_model

    def reward(self, collector, rewards, before, after, ended):
        self.replay_rewards = torch.stack((before.index.double(), self.base_before, before.bess_soc[:, collector.target]), dim=1)
        return super().reward(collector, rewards, before, after, ended)

    def sample(self, states, total):
        self.base_before = self.collector.base.clone()  # the collector moves to the next base before the reward is stored
        return super().sample(states, total)

    def update(self, batch):
        model = self.model()
        index, base, soc = batch["reward"].double().split(1, dim=1)
        index = index[:, 0].long()
        action = self.actor.deterministic_action(batch["state"])
        command = radial(action, base[:, 0], soc, self.battery, model.env.dt)
        point = self.battery.operate(soc, command[:, None, :, 0], command[:, None, :, 1], model.env.dt)
        command = torch.stack((point.active_kw, point.reactive_kvar), dim=-1)[:, 0]
        cost = model.cost(index, command) + self.loss_price * point.inverter_loss_kw[:, 0] * model.env.dt
        loss = cost.mean() * self.REWARD_SCALE
        self.optimizer.actor.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.)
        self.optimizer.actor.step()
        return {"actor_loss": loss.detach()}
