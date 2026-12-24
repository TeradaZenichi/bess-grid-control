"""DELL-07 campaign, residual PPO: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls residual_ppo.main().
Role in J1: the PPO column of the matrix structure x algorithm; the cmdp is the PPO-Lagrangian reference of H2.
"""
# Part 1 - constants (no arguments):
#   VARIANT = "cmdp" (main), "residual" (VUF only) or "fixed" (voltage as a fixed penalty); objective always unbalance
#   STAGE = "check", "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study
#
# Part 2 - check (before any study):
#   one short run to size the budget: time per episode, updates per run and whether the validation
#   score still rises at num_training_episodes (160 is a guess; PPO needs more episodes than SAC).
#   Adjust rollout_steps, num_training_episodes and initial_log_std in controllers/residual_ppo/config.json.
#
# Part 3 - optuna (small, cmdp only):
#   learning rates, ~6-8 trials; each terminal is one worker (controllers.sac.hpo.optimize on the shared SQLite).
#
# Part 4 - seeds and ablation:
#   best cmdp trial; take the first seed of 42-46 without a folder, create it at once and train it.
#   residual and fixed reuse the cmdp hyperparameters with the same seeds.
#
# Part 5 - test:
#   tools.compare_grid on the 2024 test year with all seeds (names residual_ppo/<run>),
#   beside the residual SAC and TD3.
#
# Part 6 - pack:
#   one .tgz of the study folder (optuna DB, seeds, comparison) to bring back.
#
# Open: a separate cost critic for the PPO-Lagrangian (Safety Gym form) if the shared critic is questioned.
