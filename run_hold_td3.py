# J1 Hold TD3. Plan only, one policy per objective tuple.
#
# Part 1 - constants (no arguments):
#   Keep the 7 tuples without 'economic' in controllers.objectives.COMBINATIONS.
#   A rule steers SoC toward 50%. The radial actor redistributes P and sets Q for the selected grid services.
#
# Part 2 - pilot:
#   Start with voltage, unbalance and overload together. Compare with direct control on the same services.
#   Track action saturation and recovery toward the SoC target.
#
# Part 3 - optuna:
#   Use hold_td3.main(optuna=True, study=STUDY, settings=settings) per objective tuple.
#   Search with seed 41, recheck finalists with 39 and 40 on the 12 validation weeks of 2023.
#
# Part 4 - train:
#   Freeze settings and train seeds 42-46 without external limits (35 runs).
#   Use hold_td3.trainer(settings).train(trial=RUN) with one run name shared by the five seeds.
#
# Part 5 - evaluate:
#   Pass hold_td3/<objective>/<run> to tools.compare_grid.main in a list. Join objective terms with '_'.
#   Report all seeds, four metrics and 15 scores. Reserve continuous 2024 for the frozen policies.
