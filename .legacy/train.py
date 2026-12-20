"""Run one SAC training, or an Optuna study.

Optuna: start the first terminal, wait for the training bar, then start the others.
"""
import optuna

from controllers.sac import Config, trainer


STUDY = "sac_v2"  # new name whenever the search space in SACTrainer.hpo changes
OPTUNA = True
HOURS = 10


def main():
    if not OPTUNA:
        return trainer().train()
    return optimize(Config(), trainer, STUDY)


def optimize(config, factory, name):
    folder = config.output_path(name).parents[2 if config.controller_type == "sac" else 1] / "optuna"
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=name, storage=f"sqlite:///{(folder / f'{name}.db').as_posix()}", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.HyperbandPruner(min_resource=15, max_resource=config.num_training_episodes))
    study.optimize(lambda trial: factory().hpo(trial), timeout=HOURS * 3600)
    return study


if __name__ == "__main__":
    result = main()
