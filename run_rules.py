# J1 references: idle battery and three local rules. Plan only, no policy training.
#
# Part 1 - constants (no arguments):
#   STAGE = "validation" (12 weeks of 2023) or "test" (continuous 2024)
#   NAMES = ("idle", "volt_var_watt", "phase_balance", "peak_shaving")
#
# Part 2 - evaluate:
#   Set tools.compare_grid.WINDOWS to STAGE and call compare_grid.main(NAMES).
#   Use the policies in tools.baselines.BASELINES with the same windows as run_mpc.py.
#
# Part 3 - compare:
#   Read windows.csv and summary.csv under results/<case>/grid/comparisons/<timestamp>_<stage>_all/.
#   Compare each rule with idle on cost, voltage, unbalance, overload and all 15 scores.
