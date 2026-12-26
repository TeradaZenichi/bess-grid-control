from time import time
from tools import compare_grid as c
from controllers import mpc
from controllers.base import shared_case
g = mpc.Config(); case = shared_case(g.case_path); b = next(i.config for i in case.bess if i.id == g.bess_id)
w = [x | {"episode_steps": 4} for x in c.windows(case, g)[:2]]
for n in ("mpc_economic_voltage_unbalance_overload", "edge_mpc_economic_voltage_unbalance_overload"):
    s = time(); r = c.evaluate(n, case, g, b, w); print(n, round(time() - s, 1), "s for 8 LPs + setup", r[0]["cost"])
