# J1 direct SAC. Plan only, one policy per objective tuple.
#
# Part 1 - constants (no arguments):
#   Use all 15 tuples in controllers.objectives.COMBINATIONS.
#   The actor sets total P for economic alone and per-phase P/Q for the other 14 objectives.
#
# Part 2 - pilot:
#   Start with economic paired separately with voltage, unbalance and overload. Use the corrected relative bill.
#   Compare economic alone with idle and economic MPC before adding grid penalties.
#
# Part 3 - optuna:
#   Use sac.main(optuna=True, study=STUDY, settings=settings) per objective tuple.
#   Search with seed 41, recheck finalists with 39 and 40 on the 12 validation weeks of 2023.
#
# Part 4 - train:
#   Freeze settings and train seeds 42-46 without external limits (75 runs).
#   Use sac.trainer(settings).train(trial=RUN) with one run name shared by the five seeds.
#
# Part 5 - evaluate:
#   Pass sac/<objective>/<run> to tools.compare_grid.main in a list. Join objective terms with '_'.
#   Report all seeds, four metrics and 15 scores. Reserve continuous 2024 for the frozen policies.
