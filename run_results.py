# J1 tables and figures. Plan only, use saved results.
#
# Part 1 - collect:
#   Read windows.csv and summary.csv by case, period, controller, training objective, variant and seed.
#   Keep pilots, validation and annual test results separate. Flag missing runs and retain poor outcomes.
#
# Part 2 - build the controller-by-objective matrix:
#   Score every policy and reference on all 15 combinations. Distinguish training objectives from scores.
#   Show each seed, mean and spread for learned policies. Keep deterministic references as single results.
#
# Part 3 - plot:
#   Use training.jsonl and validation.jsonl for learning curves against transitions.
#   Plot cost relative to economic MPC against voltage excess, VUF excess and transformer overload.
#
# Part 4 - export:
#   Save tables and figures for the main matrix, paired ablations, limits, transfer and OpenDSS checks.
#   Include units, case, evaluation period, seeds and source run names.
