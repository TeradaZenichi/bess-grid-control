"""DELL-07 campaign, residual SAC: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls residual_sac.main().
"""
# Part 1 - constants (no arguments):
#   VARIANT = "cmdp" (main), "residual" (VUF only) or "fixed" (voltage as a fixed penalty); objective always unbalance
#   STAGE = "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study (search space: actor_lr, critic_lr, RESIDUAL, MULTIPLIER_LR)
#
# Part 2 - optuna (cmdp only):
#   controllers.sac.hpo.optimize on the shared SQLite; each terminal is one worker; ~20-24 trials of ~2 h,
#   80 episodes with pruning, score on the validation weeks.
#
# Part 3 - seeds and ablation:
#   best cmdp trial; take the first seed of 42-46 without a folder, create it at once and train it.
#   residual and fixed reuse the cmdp hyperparameters with the same seeds (H2: what the CMDP adds).
#
# Part 4 - test:
#   tools.compare_grid on the 2024 test year with all seeds of the three variants, against edge MPC,
#   rules, economic MPC and mpc_perfect (results of run_mpc.py).
#
# Part 5 - pack and verify:
#   one .tgz of the study folder; then the OpenDSS replay of the final agent
#   (tools.verification.evaluate_controller with evaluation.replay).
