"""Debug one MPC run in closed loop on one validation week (Torch environment, one lane)."""
from controllers.base import Config, shared_case
from controllers.episodes import split_episodes
from tools.compare_grid import evaluate


# mpc (economic, node_cost), mpc_perfect, edge_voltage, edge_unbalance, edge_overload, edge_all
CONTROLLER = "mpc"
WEEK = 0  # validation week, 0..11 (one per month)


config = Config.controller("mpc")
case = shared_case(config.case_path)
bess = next(item.config for item in case.bess if item.id == config.bess_id)
week = split_episodes(case)[1][WEEK]
rows = evaluate(CONTROLLER, case, config, bess, [week])
print(rows[0])
