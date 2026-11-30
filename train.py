"""Run SAC training/HPO from the terminal or editor debugger."""
from datetime import datetime, timezone

from controllers.sac.train import SACTrainer


CAMPAIGN = False


def main():
    trainer = SACTrainer()
    if not CAMPAIGN:
        return trainer.hpo()

    run = datetime.now(timezone.utc).strftime("trial_%Y%m%d_%H%M%S_%f")
    for gamma in (0.99, 0.999):
        for seed in (42, 43, 44):
            trainer.config.gamma, trainer.config.seed = gamma, seed
            trainer.train(trial=f"{run}_gamma_{gamma}")


if __name__ == "__main__":
    result = main()
