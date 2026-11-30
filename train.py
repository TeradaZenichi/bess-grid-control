"""Run SAC training/HPO from the terminal or editor debugger."""
from datetime import datetime, timezone

from controllers.sac.train import SACTrainer


CAMPAIGN = False


if __name__ == "__main__":
    trainer = SACTrainer()
    if CAMPAIGN:
        run = datetime.now(timezone.utc).strftime("trial_%Y%m%d_%H%M%S_%f")
        for gamma in (0.99, 0.999):
            for seed in (42, 43, 44):
                trainer.config.gamma, trainer.config.seed = gamma, seed
                trainer.train(trial=f"{run}_gamma_{gamma}")
    else:
        result = trainer.hpo()
