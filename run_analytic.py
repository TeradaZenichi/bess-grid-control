# J1 direct ValueAnalytic. Plan only, one policy per objective tuple.
#
# Part 1 - constants (no arguments):
#   Use all 15 tuples in controllers.objectives.COMBINATIONS.
#   Use six structured actions with loss_reserve=True. Learn the continuation value from the next SoC and replayed features.
#
# Part 2 - pilot:
#   Start with all four objectives. Compare the best and last checkpoints and track grid penalties near minimum SoC.
#   Repeat with loss_reserve=False in run_ablation.py using the same seeds.
#
# Part 3 - optuna:
#   Use analytic.main(optuna=True, study=STUDY, settings=settings) per objective tuple.
#   Search with seed 41, recheck finalists with 39 and 40 on the 12 validation weeks of 2023.
#
# Part 4 - train:
#   Freeze settings and train seeds 42-46 without external limits (75 runs).
#   Use analytic.trainer(settings).train(trial=RUN) with one run name shared by the five seeds.
#
# Part 5 - evaluate:
#   Pass analytic/<objective>/<run> to tools.compare_grid.main in a list. Join objective terms with '_'.
#   Report all seeds, four metrics and 15 scores. Reserve continuous 2024 for the frozen policies.
