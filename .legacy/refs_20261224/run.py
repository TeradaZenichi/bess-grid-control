"""One reference controller with the corrected EV reading: python -m refs_20261224.run <name> <windows> <part> <parts> [short]."""
import ast
from pathlib import Path
import sys

import pandas as pd
import torch

from controllers import base, mpc
from controllers.mpc import balance
from tools import compare_grid


OUTPUT = Path("results/refs_20261224")
original = base.Config.controller.__func__


def chosen():
    """Forecast settings of step 1 (the "Chosen:" line of mpc_forecast)."""
    line = next(line for line in (OUTPUT / "forecast.txt").read_text(encoding="utf-8").splitlines() if line.startswith("Chosen: "))
    return ast.literal_eval(line.removeprefix("Chosen: "))


if __name__ == "__main__":
    torch.set_num_threads(2)
    name, group, part, parts, short = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), len(sys.argv) > 5
    settings = {} if short else chosen()  # in memory only: config.json does not change
    base.Config.controller = classmethod(lambda cls, kind=None, extra=None: original(
        cls, kind, (extra or {}) | (settings if kind == "mpc" else {})))
    config = mpc.Config()
    case = base.shared_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    if name == "balance":
        compare_grid.policy = lambda *_: balance.policy(case, bess)
    compare_grid.WINDOWS = group
    windows = [w | ({"episode_steps": 4} if short else {}) for w in compare_grid.windows(case, config)[part::parts]]
    rows = compare_grid.evaluate(name, case, config, bess, windows)
    pd.DataFrame(rows).to_csv(OUTPUT / f"{'short_' if short else ''}{group}_{name}_{part}.csv", index=False)
    print("DONE", {key: getattr(config, key) for key in ("forecast", "forecast_days", "terminal_price")})
