"""Edge MPC with and without the loss margin on the validation weeks: python -m night_20261223.edge <case> [short]."""
import json
import sys
from time import perf_counter

import torch

from controllers import mpc
from controllers.base import shared_case
from controllers.residual_sac.residual import loss_margin
from night_20261222 import run
from night_20261222.agents import RESULTS
from tools import compare_grid


VU = ("economic", "voltage", "unbalance")
CASES = {"edge_VU": (VU, 0), "edge_VU_margin": (VU, 1), "edge_VUO_margin": ((*VU, "overload"), 1)}


if __name__ == "__main__":
    torch.set_num_threads(3)
    name, short = sys.argv[1], len(sys.argv) > 2
    started, config = perf_counter(), mpc.Config()
    case = shared_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    objectives, use = CASES[name]
    floor = bess["soc_min_frac"] + use * loss_margin(bess, case.dt_h) / bess["e_cap_kwh"]
    act = mpc.policy(case, bess | {"soc_min_frac": floor}, objectives)  # only the plan sees the higher floor
    run.sac_policy = lambda *_: act
    windows = [w | ({"episode_steps": 8} if short else {}) for w in compare_grid.windows(case, config)]
    result = run.score(None, case, config, bess, windows)
    folder = RESULTS / (("short_" if short else "") + name)
    folder.mkdir(parents=True)
    row = dict(job=name, minutes=(perf_counter() - started) / 60, floor=floor, best_steps=0, curve=[], best=result, last=result)
    (folder / "row.json").write_text(json.dumps(row, indent=1))
    print(json.dumps(row))
