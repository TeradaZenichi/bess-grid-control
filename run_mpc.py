# J1 MPC references. Plan only, no policy training.
#
# Part 1 - select the same windows as run_rules.py (no arguments):
#   STAGE = "validation" (12 weeks of 2023) or "test" (continuous 2024).
#
# Part 2 - build NAMES from controllers.objectives.COMBINATIONS (18 controllers):
#   Use "mpc" for ("economic",) and "mpc_" + "_".join(terms) for the other 14 tuples (Edge MPC).
#   Add "mpc_perfect" as a perfect-forecast reference, "mpc+volt_var_watt" and "mpc+phase_balance" (radial).
#   Leave idle and standalone rules to run_rules.py.
#
# Part 3 - evaluate:
#   Set tools.compare_grid.WINDOWS to STAGE and call compare_grid.main(NAMES).
#   Read per-window metrics in windows.csv and compare all 15 scores in summary.csv.
#
# Part 4 - separate CMDP calibration:
#   Run only "mpc_economic_voltage_unbalance" on "train" blocks.
#   Divide total voltage excess by total active steps to get the budget in pu.h per step.
#
# Part 5 - optional parallel runs on DELL-07:
#   Let each terminal claim one pending name at a time and call compare_grid.main((name,)).
#   Collect all 18 completed results for the same stage before packing the campaign as .tgz.
