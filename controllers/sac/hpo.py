"""Optuna study shared by the SAC trainers: start the first terminal, wait for the training bar, then the others."""
import optuna
from optuna.study import MaxTrialsCallback

from ..base import case_folder


def optimize(config, factory, name):
    """TPE search of factory().hpo(trial) in results/<case>/<objective>/<controller>[/<run>]/optuna/<name>.db."""
    folder = case_folder(config.case_path) / "_".join(config.objectives) / config.controller_type / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name, storage=f"sqlite:///{(folder / f'{name}.db').as_posix()}", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.HyperbandPruner(min_resource=15, max_resource=config.num_training_episodes))
    study.optimize(lambda trial: factory().hpo(trial), callbacks=[MaxTrialsCallback(config.trials, None)])  # all workers together
    return study
