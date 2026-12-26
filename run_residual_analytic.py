# J1 residual Analytic. Plan only, one policy per objective tuple.
#
# Part 1 - constants (no arguments):
#   Keep the 7 tuples containing 'economic' and at least one grid service in controllers.objectives.COMBINATIONS.
#   The economic MPC sets total P and reserves inverter losses. Train the radial correction without a critic.
#
# Part 2 - pilot:
#   Start with all four objectives. Compare with the economic MPC and residual PPO.
#   Check that executed total P matches the MPC and track grid penalties, wear and inverter losses.
#
# Part 3 - optuna:
#   Use residual_analytic.main(optuna=True, study=STUDY, settings=settings) per objective tuple.
#   Search with seed 41, recheck finalists with 39 and 40 on the 12 validation weeks of 2023.
#
# Part 4 - train:
#   Freeze settings and train seeds 42-46 without external limits (35 runs).
#   Use residual_analytic.trainer(settings).train(trial=RUN) with one run name shared by the five seeds.
#
# Part 5 - evaluate:
#   Pass residual_analytic/<objective>/<run> to tools.compare_grid.main in a list. Join objective terms with '_'.
#   Report all seeds, four metrics and 15 scores. Reserve continuous 2024 for the frozen policies.
#
# Separate experiments outside the main matrix:
#   Once limit schedules exist, repeat training with events in 50% of episodes under a separate run name.
#   Use run_robustness.py to evaluate both frozen policies with and without the same external limits.
