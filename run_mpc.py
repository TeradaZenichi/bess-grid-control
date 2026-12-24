"""DELL-07 campaign, references (nothing to train): one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time.
"""
# Part 1 - constants (no arguments):
#   STAGE = "validation" or "test" (compare_grid WINDOWS)
#   NAMES = CONTROLLERS of tools/compare_grid.py (rules, economic MPC, edge MPCs mpc_economic_*, combinations)
#
# Part 2 - claim one name per process:
#   take the first name of NAMES without a result folder and create that folder at once,
#   so three terminals running the same command split the names (the edge MPCs are the slow ones).
#
# Part 3 - evaluate:
#   tools.compare_grid.evaluate of that name on the windows of STAGE; write windows.csv and summary.csv
#   under results/<case>/grid/comparisons/<STAGE>/<name>/.
#
# Part 4 - check before the learned agents:
#   voltage budget of the residual CMDP on 5bus_v3 (excess of mpc_economic_voltage_unbalance on the training blocks).
#
# Part 5 - pack:
#   when every name has a result, one .tgz of results/<case>/grid/comparisons/<STAGE>/ to bring back.
#
# Open: edge MPC weights fixed (1000/100/1000) or tuned on the training data like the rules.
