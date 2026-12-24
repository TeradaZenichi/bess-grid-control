"""DELL-07 campaign, direct PPO: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls ppo.main().
Role in J1: the PPO column of the matrix structure x algorithm.
"""
# Part 1 - constants (no arguments):
#   OBJECTIVES = ("economic",) or ("economic", "unbalance")
#   STAGE = "check", "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study
#
# Part 2 - check (before any study):
#   one short run to size the budget: time per episode, updates per run and whether the validation
#   score still rises at num_training_episodes (160 is a guess; PPO needs more episodes than SAC).
#   Adjust rollout_steps, num_training_episodes and initial_log_std in controllers/ppo/config.json.
#
# Part 3 - optuna (small):
#   learning rates and gamma, ~6-8 trials, only for economic;
#   each terminal is one worker (controllers.sac.hpo.optimize on the shared SQLite).
#
# Part 4 - seeds:
#   read the best trial; take the first seed of 42-46 without a folder, create it at once and train it.
#
# Part 5 - test:
#   tools.compare_grid on the 2024 test year with all seeds (names ppo/<objective>/<run>),
#   beside the direct SAC and TD3.
#
# Part 6 - pack:
#   one .tgz of the study folder (optuna DB, seeds, comparison) to bring back.
