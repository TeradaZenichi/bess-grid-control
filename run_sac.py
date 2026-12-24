"""DELL-07 campaign, direct SAC: one simple run per terminal, same command in every terminal.

Plan only, nothing implemented yet; parts are done one at a time. Each stage calls sac.main().
"""
# Part 1 - constants (no arguments):
#   OBJECTIVES = ("economic",) (E, B1), ("economic", "unbalance") (E+U) or controllers.objectives.TERMS (E+V+U+O)
#   STAGE = "optuna", "seeds" or "test"
#   STUDY = name of the Optuna study (new name whenever the search space in SACTrainer.hpo changes)
#
# Part 2 - optuna:
#   controllers.sac.hpo.optimize on the shared SQLite; each terminal is one worker
#   (start the first terminal, wait for the training bar, then the others).
#
# Part 3 - seeds:
#   read the best trial of STUDY; take the first seed of 42-46 without a folder, create it at once and train it.
#
# Part 4 - test:
#   tools.compare_grid on the 2024 test year (continuous) with all seeds of the run.
#
# Part 5 - pack:
#   one .tgz of the study folder (optuna DB, seeds, comparison) to bring back.
#
# Open: Optuna only for E (and E+U as a negative result?); does E+V+U+O enter J1?
