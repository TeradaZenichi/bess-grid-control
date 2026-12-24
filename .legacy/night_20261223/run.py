"""One run of the last round: python -m night_20261223.run <job> [short]."""
import json
import sys
from time import perf_counter

from controllers import mpc
from controllers.base import shared_case
from controllers.mpc.economic import EconomicMPC
from controllers.residual_sac.residual import loss_margin
from night_20261222 import run
from night_20261222.agents import RESULTS
from tools import compare_grid

from .jobs import JOBS


def rule_margin(name, short):
    """mpc+phase_balance with the loss margin of the residual agents, scored as the trained runs."""
    started, config = perf_counter(), mpc.Config()
    case = shared_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    EconomicMPC.margin = loss_margin(bess, case.dt_h)
    act = compare_grid.policy("mpc+phase_balance", case, bess, None)
    run.sac_policy = lambda *_: act
    windows = [w | ({"episode_steps": 8} if short else {}) for w in compare_grid.windows(case, config)]
    result = run.score(None, case, config, bess, windows)
    folder = RESULTS / (("short_" if short else "") + name)
    folder.mkdir(parents=True)
    row = dict(job=name, minutes=(perf_counter() - started) / 60, best_steps=0, curve=[], best=result, last=result)
    (folder / "row.json").write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    name, short = sys.argv[1], len(sys.argv) > 2
    run.JOBS = JOBS
    (run.main if JOBS[name] else rule_margin)(name, short)
