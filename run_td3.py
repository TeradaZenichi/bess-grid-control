"""DELL-07 campaign, direct TD3: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls td3.main().
Role in J1: the TD3 column of the matrix structure x algorithm.
"""
# Part 1 - constants (no arguments):
#   OBJECTIVES = ("economic",) or ("economic", "unbalance")
#   STAGE = "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study
#
# Part 2 - optuna (small):
#   literature defaults (exploration 0.1, target noise 0.2, policy delay 2) and a short search of the learning
#   rates, ~6-8 trials, only for economic; each terminal is one worker
#   (controllers.sac.hpo.optimize on the shared SQLite).
#
# Part 3 - seeds:
#   read the best trial; take the first seed of 42-46 without a folder, create it at once and train it.
#
# Part 4 - test:
#   tools.compare_grid on the 2024 test year with all seeds (names td3/<objective>/<run>),
#   beside the direct SAC and PPO.
#
# Part 5 - pack:
#   one .tgz of the study folder (optuna DB, seeds, comparison) to bring back.
#
# Open: whether the direct E+U enters (expected negative result, as SAC).
