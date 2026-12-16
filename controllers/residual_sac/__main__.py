"""Train one residual SAC run (python -m controllers.residual_sac)."""
from . import trainer


if __name__ == "__main__":
    trainer().train()
