"""Train one residual SAC run (python -m controllers.residual_sac)."""
from . import Config, trainer


OPTUNA = False


if __name__ == "__main__":
    if OPTUNA:
        from train import optimize
        config = Config()
        optimize(config, trainer, f"{config.variant}_radial_v1")
    else:
        trainer().train()
