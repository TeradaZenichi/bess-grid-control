"""Could OpenDSS replace the differentiable simulator? Voltage sensitivities by central differences against Torch, time of one
power flow."""
from time import perf_counter
import numpy as np
import torch
from controllers import mpc
from controllers.base import shared_case
from controllers.common.meter import Meter
from controllers.objectives import Objectives
from opendss_environment import Action, EnvironmentConfig, MicrogridEnv, PhaseAction
from powerflow_torch_environment import MicrogridEnv as TorchEnv
from .analytic import GridStep, ev_table

torch.set_num_threads(4)
config, step = mpc.Config(), 10000
env = MicrogridEnv(EnvironmentConfig(config.case_path, 2, start_step=step))
env.reset(seed=0)
idle = dict.fromkeys("abc", 0.)
env.step(env.compose_actions(Action(bess={config.bess_id: PhaseAction(idle, idle)})))
dss = env.dss._dss
loads = [n for n in dss.Loads.AllNames() if config.bess_id in n.lower()]
print("BESS loads", loads, "tolerance", dss.Solution.Convergence())
order = [n.lower() for n in dss.Circuit.YNodeOrder()]


def volts():
    v = np.array(dss.Circuit.YNodeVArray()).reshape(-1, 2)
    return dict(zip(order, np.hypot(*v.T)))


dss.Solution.Solve()
start = perf_counter()
for i in range(100):
    dss.Loads.Name(loads[0]), dss.Loads.kW(1e-3 * (i % 2)), dss.Solution.Solve()
print(f"OpenDSS solve {(perf_counter() - start) / 100 * 1e3:.3f} ms")
names = dss.Loads.AllNames()
start = perf_counter()
for i in range(100):
    for name in names:
        dss.Loads.Name(name)
        dss.Loads.kW(dss.Loads.kW()), dss.Loads.kvar(dss.Loads.kvar())
    dss.Solution.Solve()
print(f"with all {len(names)} loads rewritten {(perf_counter() - start) / 100 * 1e3:.3f} ms")
sides = []
for sign in (1, -1):
    dss.Loads.Name(loads[0]), dss.Loads.kW(sign * .1), dss.Loads.kvar(0), dss.Solution.Solve()
    sides.append(volts())

case = shared_case(config.case_path)
bess = next(b.config for b in case.bess if b.id == config.bess_id)
o, m = Objectives(config, case, bess), Meter(case, bess)
weights = {k: v for k, v in o.grid().items() if k in ("voltage", "unbalance", "branch_overload")}
sim = TorchEnv(case, num_envs=64, device="cpu", dtype=torch.float64, controllers={"b1": o.scope(weights)})
model = GridStep(sim, m.target, m.meter, m.columns, o.buses, weights, (o.v_min, o.v_max, o.vuf_max), ev_table(case))
one = torch.zeros((1, 3, 2), dtype=torch.float64)
one[0, 0, 0] = .1  # positive charges, as the OpenDSS load
with torch.no_grad():
    up, down = (model.voltage(torch.tensor([step]), s * one)[0].norm(dim=-1) for s in (1, -1))
pairs = []
for i, name in enumerate(case.network.nodes):
    if i < len(up) and name.lower() in order and name.split(".")[0] in o.buses:
        a, b = sides[0][name.lower()], sides[1][name.lower()]
        pairs.append(((a - b) / (a + b) * 2, float((up[i] - down[i]) / (up[i] + down[i]) * 2)))
pairs = np.array(pairs)
print(len(pairs), "nodes; relative voltage change of 0.2 kW: largest", np.abs(pairs).max(0), "largest gap", np.abs(pairs[:, 0] - pairs[:, 1]).max())
