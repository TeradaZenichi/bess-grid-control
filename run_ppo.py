"""DELL-07 campaign, PPO direct and residual: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls ppo.main() or
residual_ppo.main(). Role in J1: the PPO column of the matrix structure x algorithm;
the residual cmdp is the PPO-Lagrangian reference of H2.
"""
# Part 1 - constants (no arguments):
#   STRUCTURE = "direct" (controllers.ppo) or "residual" (controllers.residual_ppo)
#   OBJECTIVE = "node_cost" or "unbalance" (direct) / VARIANT = "cmdp", "residual" or "fixed" (residual)
#   STAGE = "check", "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study
#
# Part 2 - check (before any study):
#   one short run per structure to size the budget: time per episode, updates per run and whether the validation
#   score still rises at num_training_episodes (160 is a guess; PPO needs more episodes than SAC).
#   Adjust rollout_steps, num_training_episodes and initial_log_std in the config.json files.
#
# Part 3 - optuna (small):
#   learning rates (and gamma for the direct agent), ~6-8 trials, only for direct node_cost and residual cmdp;
#   each terminal is one worker (controllers.sac.hpo.optimize on the shared SQLite).
#
# Part 4 - seeds:
#   read the best trial; take the first seed of 42-46 without a folder, create it at once and train it.
#   residual and fixed reuse the cmdp hyperparameters with the same seeds.
#
# Part 5 - test:
#   tools.compare_grid on the 2024 test year with all seeds (names ppo/<objective>/<run>, residual_ppo/<run>),
#   beside the SAC and TD3 of the same structure.
#
# Part 6 - pack:
#   one .tgz of the study folder (optuna DB, seeds, comparison) to bring back.
#
# Open: a separate cost critic for the PPO-Lagrangian (Safety Gym form) if the shared critic is questioned.
