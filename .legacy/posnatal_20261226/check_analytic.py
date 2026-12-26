"""Analytic step against the environment (terms) and finite differences (gradient): python -m posnatal_20261226.check_analytic."""
from time import perf_counter
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction
from controllers import mpc
from controllers.base import shared_case
from controllers.common.meter import Meter
from controllers.objectives import Objectives
from .analytic import GridStep, ev_table

torch.set_num_threads(4)
config = mpc.Config()
case = shared_case(config.case_path)
bess = next(b.config for b in case.bess if b.id == config.bess_id)
start = perf_counter()
ev = ev_table(case)
print(f"EV table {perf_counter() - start:.0f} s")
o, m = Objectives(config, case, bess), Meter(case, bess)
weights = {k: v for k, v in o.grid().items() if k in ("voltage", "unbalance", "branch_overload")}
n = 256
env = MicrogridEnv(case, num_envs=n, device="cpu", dtype=torch.float64, controllers={"b1": o.scope(weights)})
torch.manual_seed(0)
index = torch.randint(0, 35000, (n,))
env.reset(start_step=index.tolist(), episode_steps=1)
command = (torch.rand((n, 3, 2), dtype=torch.float64) - .5) * 16
action = env.zero_bess.clone()
action[:, m.target] = command / env.base_kva
_, _, _, _, info = env.step(TensorAction(bess=action))
executed = torch.stack((info["executed_bess"].active_kw, info["executed_bess"].reactive_kvar), dim=-1)[:, m.target]
model = GridStep(env, m.target, m.meter, m.columns, o.buses, weights, (o.v_min, o.v_max, o.vuf_max), ev)
terms = model.terms(index, executed)
for name, value in terms.items():
    true = -info["rewards"]["terms"]["b1"][name] * case.dt_h
    print(name, "max difference", float((value - true).abs().max()), "of max", float(true.max()))
x = executed.clone().requires_grad_()
start = perf_counter()
model.cost(index, x).sum().backward()
print(f"gradient step {perf_counter() - start:.3f} s for {n}")
worst = 0
for i in range(3):
    for j in range(2):
        d = torch.zeros_like(executed)
        d[:, i, j] = 1e-4
        numeric = (model.cost(index, executed + d) - model.cost(index, executed - d)) / 2e-4
        gap = (numeric - x.grad[:, i, j]).abs()
        print(i, j, "gradient difference: median", float(gap.median()), "99 %", float(gap.quantile(.99)), "mean size", float(numeric.abs().mean()))
