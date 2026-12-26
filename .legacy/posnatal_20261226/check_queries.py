"""Exact gradient against the two-query Gaussian estimator (Gupta, Kekatos, Jin), for a simulator without derivatives."""
from time import perf_counter
import numpy as np
import torch
from controllers import mpc
from controllers.base import shared_case
from controllers.common.meter import Meter
from controllers.objectives import Objectives
from powerflow_torch_environment import MicrogridEnv as TorchEnv
from .analytic import GridStep, ev_table

torch.set_num_threads(4)
config = mpc.Config()
case = shared_case(config.case_path)
bess = next(b.config for b in case.bess if b.id == config.bess_id)
o, m = Objectives(config, case, bess), Meter(case, bess)
weights = {k: v for k, v in o.grid().items() if k in ("voltage", "unbalance", "branch_overload")}
sim = TorchEnv(case, num_envs=64, device="cpu", dtype=torch.float64, controllers={"b1": o.scope(weights)})
model = GridStep(sim, m.target, m.meter, m.columns, o.buses, weights, (o.v_min, o.v_max, o.vuf_max), ev_table(case))
torch.manual_seed(0)
index = torch.randint(0, 35000, (1024,))
x = ((torch.rand((1024, 3, 2), dtype=torch.float64) - .5) * 16).requires_grad_()
start = perf_counter()
model.cost(index, x).sum().backward()
print(f"Torch cost and exact gradient, 1024 states: {perf_counter() - start:.2f} s")
exact, x = x.grad.flatten(1), x.detach()
with torch.no_grad():
    for queries in (1, 6, 30):
        guess = torch.zeros_like(exact)
        for _ in range(queries):
            d = torch.randn_like(x)
            guess += ((model.cost(index, x + .1 * d) - model.cost(index, x - .1 * d)) / .2)[:, None] * d.flatten(1) / queries
        rows = exact.norm(dim=1) > 1e-6
        single = torch.cosine_similarity(guess[rows], exact[rows]).mean()
        batches = [torch.cosine_similarity(g.mean(0), e.mean(0), dim=0) for g, e in zip(guess.split(256), exact.split(256))]
        print(f"{2 * queries} power flows per state: cosine with the exact gradient {single:.2f} per state, {np.mean(batches):.2f} mean of 256")
