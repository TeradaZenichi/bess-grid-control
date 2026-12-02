"""Run one SAC training, or an Optuna study.

Optuna: start the first terminal, wait for the training bar, then start the others.
"""
import optuna

from controllers.sac import Config
from controllers.sac.train import SACTrainer


STUDY = "sac_v1"  # new name whenever the search space in SACTrainer.hpo changes
OPTUNA = True
HOURS = 10


def main():
    if not OPTUNA:
        return SACTrainer().train()
    config = Config()
    folder = config.output_path(STUDY).parents[2] / "optuna"  # .../<case>/sac/<mode>/<reward_term>/optuna
    folder.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=STUDY, storage=f"sqlite:///{(folder / f'{STUDY}.db').as_posix()}", load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(constant_liar=True),
        pruner=optuna.pruners.HyperbandPruner(min_resource=15, max_resource=config.num_training_episodes))
    study.optimize(lambda trial: SACTrainer().hpo(trial), timeout=HOURS * 3600)
    return study


if __name__ == "__main__":
    result = main()
