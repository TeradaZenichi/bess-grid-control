"""DELL-07 campaign, residual TD3: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls residual_td3.main().
Role in J1: the TD3 column of the matrix structure x algorithm.
"""
# Part 1 - constants (no arguments):
#   VARIANT = "cmdp" (main), "residual" (VUF only) or "fixed" (voltage as a fixed penalty); objective always unbalance
#   STAGE = "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study
#
# Part 2 - optuna (small, cmdp only):
#   literature defaults (exploration 0.1, target noise 0.2, policy delay 2) and a short search of the learning
#   rates, ~6-8 trials; each terminal is one worker (controllers.sac.hpo.optimize on the shared SQLite).
#
# Part 3 - seeds and ablation:
#   best cmdp trial; take the first seed of 42-46 without a folder, create it at once and train it.
#   residual and fixed reuse the cmdp hyperparameters with the same seeds.
#
# Part 4 - test:
#   tools.compare_grid on the 2024 test year with all seeds (names residual_td3/<run>),
#   beside the residual SAC and PPO.
#
# Part 5 - pack:
#   one .tgz of the study folder (optuna DB, seeds, comparison) to bring back.
