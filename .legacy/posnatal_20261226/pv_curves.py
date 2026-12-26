"""Volt-Var and Volt-Watt curves of the rooftop inverters of 5bus_v3 (battery idle, EVs as recorded), for paper C1.

Without storage every 15 min step is independent, so a curve is judged on any set of steps in one batch. The droop is
solved together with the power flow (steady state of the inverter), and its last iterations keep gradients: the
breakpoints can be tuned through the simulator. The MV plant (pv1) keeps its fixed power factor."""
import numpy as np
import torch
from powerflow_torch_environment import MicrogridEnv

from controllers import mpc
from controllers.base import shared_case
from controllers.episodes import split_episodes
from .analytic import ev_table

KVA_PER_KWP = 1.0  # inverter rating over the largest output of each phase, as in the case
DAMPING, ITERATIONS, GRADIENT = .25, 200, 16  # slow enough for steep curves to settle
LIMIT = 1.05


class Roofs:
    def __init__(self, scale=1., kva=KVA_PER_KWP):
        self.case = shared_case(mpc.Config().case_path)
        self.env = env = MicrogridEnv(self.case, num_envs=1, device="cpu", dtype=torch.float64)
        self.sim, self.dt = env.sim, env.dt
        self.ev = torch.as_tensor(ev_table(self.case))
        self.available = env.pv_available.clone()
        self.roof = torch.tensor([self.case.pv[i].id != "pv1" for i in env._pv_devices]) & (self.available.amax(0) > 0)
        self.available[:, self.roof] *= scale
        self.rating = self.available.amax(0) * kva
        self.names = [f"{self.case.pv[i].id}" for i in env._pv_devices]
        nodes = [n.rsplit(".", 1) for n in self.case.network.nodes]
        self.lv = [i for i, (bus, phase) in enumerate(nodes) if ("_lv" in bus or "_f" in bus) and phase in "123"]
        self.vuf_buses = [i for i, b in enumerate(self.sim.diagnostics.three_phase_buses) if "_lv" in b or "_f" in b]
        self.t4 = [i for i, e in enumerate(self.case.network.elements) if e.name.lower().startswith("transformer")]
        train, validation = split_episodes(self.case)
        steps = lambda windows: np.concatenate([np.arange(w["start_step"], w["end_step_exclusive"]) for w in windows])
        years = self.case.timestamps.tz_convert("Europe/Zurich").year
        self.sets = {"train": steps(train), "validation": steps(validation), "test": np.flatnonzero(years == 2024)}

    def step(self, voltage, held, base, available, curve):
        """One damped iteration of inverter and power flow; voltage of the load nodes, held (p, q) of the roofs."""
        solver, sim = self.sim.solver, self.sim
        padded = solver._assemble(voltage)
        v = sim.pv_voltages(padded[:, :-1], available.shape[1])
        p, q = curve(v, available, self.rating)
        fixed = torch.stack((available, available * self.sim.pv.tan_phi), dim=-1)
        target = torch.where(self.roof[:, None], torch.stack((p, q), dim=-1), fixed)
        held = target if held is None else held + DAMPING * (target - held)
        self.mismatch = (target - held).abs().sum((1, 2))  # kVA between the curve and the operating point; zero at equilibrium
        power = base.clone()
        power[:, self.slice] = held[:, sim.pv_slots] * sim.pv_fractions[:, None]
        voltage = solver._no_load + solver._z(solver._current(padded, power / self.env.base_kva)[0][:, solver.load])
        return voltage, held

    def solve(self, index, curve):
        env, sim = self.env, self.sim
        loads, available = env.loads[index], self.available[index]
        zero = loads.new_zeros((len(index), len(sim.bess_leg_devices), 2))
        ev = self.ev[index][:, sim.ev_legs] * sim.ev_fractions * loads.new_tensor((-1., 1.))
        base = torch.cat((loads, zero, zero.new_zeros((len(index), len(sim.pv_slots), 2)), ev), dim=1)
        start = loads.shape[1] + zero.shape[1]
        self.slice = slice(start, start + len(sim.pv_slots))
        voltage, held = sim.solver._no_load.expand(len(index), -1, -1), None
        with torch.no_grad():
            for k in range(ITERATIONS):
                previous = voltage
                voltage, held = self.step(voltage, held, base, available, curve)
                if k > 5 and (voltage - previous).abs().amax() < 1e-7:
                    break
        self.gap = float((voltage - previous).abs().amax())
        for _ in range(GRADIENT if torch.is_grad_enabled() else 1):
            voltage, held = self.step(voltage, held, base, available, curve)
        return sim.solver._assemble(voltage)[:, :-1], held, available

    def metrics(self, index, curve):
        """Per step: over-voltage above LIMIT and 1.10 (pu.h, summed over LV phase nodes), under-voltage, any-node flag,
        curtailed and available kWh, VUF excess, transformer overload, absorbed kvarh."""
        voltage, held, available = self.solve(index, curve)
        v = voltage[:, self.lv].norm(dim=-1)
        roof = self.roof
        terminals = self.sim.diagnostics.terminal_view(self.t4)(voltage)
        loading = terminals.current_amps.norm(dim=-1) / self.sim.diagnostics.ratings[self.t4]
        losses = self.sim.diagnostics.terminals(voltage).losses_kva[:, 0] * self.dt
        return {"mismatch": self.mismatch * self.dt, "unsettled": (self.mismatch > .1).double(), "losses": losses, "over": (v - LIMIT).relu().sum(1) * self.dt, "over110": (v - 1.1).relu().sum(1) * self.dt,
                "under": (.95 - v).relu().sum(1) * self.dt, "hours": (v.amax(1) > LIMIT + 1e-4).double() * self.dt,
                "curtailed": (available - held[..., 0])[:, roof].sum(1) * self.dt, "available": available[:, roof].sum(1) * self.dt,
                "vuf": (self.sim.diagnostics.voltage_unbalance_pct(voltage)[:, self.vuf_buses] - 2).relu().sum(1) * self.dt,
                "overload": (loading - 1).relu().sum((1, 2)) * self.dt, "kvarh": held[..., 1][:, roof].abs().sum(1) * self.dt,
                "vmax": v.amax(1)}

    @torch.no_grad()
    def score(self, curve, name="validation", batch=2048, stride=1):
        index = torch.as_tensor(self.sets[name][::stride])
        rows = [self.metrics(part, curve) for part in index.split(batch)]
        joined = {k: torch.cat([row[k] for row in rows]) for k in rows[0]}
        result = {k: float(v.sum()) * stride for k, v in joined.items() if k != "vmax"}
        return result | {"vmax": float(joined["vmax"].max()), "curtailed_pct": 100 * result["curtailed"] / result["available"], "gap": self.gap}


def fixed_pf(cos):
    tan = -float(np.tan(np.arccos(cos)))
    return lambda v, available, rating: (torch.minimum(available, rating * cos), torch.minimum(available, rating * cos) * tan)


def droop(v3, v4, qmax, v5=9., v6=9.1, v1=.92, v2=.98):
    """Volt-Var: absorbs up to qmax (of the rating) between v3 and v4, injects below v2. Volt-Watt: the output falls from
    all of the available power at v5 to zero at v6. Q has priority when the rating is full."""
    def curve(v, available, rating):
        q = qmax * rating * (((v2 - v) / (v2 - v1)).clamp(0, 1) - ((v - v3) / (v4 - v3)).clamp(0, 1))
        q = torch.where(available > 0, q, 0)
        p = available * (1 - ((v - v5) / (v6 - v5)).clamp(0, 1))
        return torch.minimum(p, (rating.square() - q.square()).clamp_min(1e-12).sqrt()), q
    return curve


REFERENCES = {
    "fp 1 (caso)": fixed_pf(1.), "fp 0,95 fixo": fixed_pf(.95), "fp 0,90 fixo": fixed_pf(.90),
    "Volt-Var IEEE 1547 B": droop(1.02, 1.08, .44), "Volt-Var VDE 4105": droop(1.03, 1.07, .436, v1=.93, v2=.97),
    "Volt-Watt IEEE 1547": droop(1.02, 1.08, 0., 1.06, 1.10),
    "Volt-Var + Volt-Watt IEEE": droop(1.02, 1.08, .44, 1.06, 1.10),
    "Volt-Watt 1,03-1,07": droop(1.02, 1.08, 0., 1.03, 1.07), "Volt-Var 1,00-1,04 + Volt-Watt 1,03-1,07": droop(1.0, 1.04, .44, 1.03, 1.07),
}

if __name__ == "__main__":
    import sys
    torch.set_num_threads(3)
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.
    roofs = Roofs(scale)
    print("roof phases", int(roofs.roof.sum()), "kW", float(roofs.available.amax(0)[roofs.roof].sum()))
    for name, curve in REFERENCES.items():
        r = roofs.score(curve, stride=4)
        print(f"{name:42s} over {r['over']:7.2f} hours {r['hours']:5.0f} vmax {r['vmax']:.3f} under {r['under']:.2f} curt {r['curtailed_pct']:5.2f} % "
              f"vuf {r['vuf']:6.1f} overload {r['overload']:6.2f} kvarh {r['kvarh']:7.0f} gap {r['gap']:.0e}", flush=True)
