"""Train the current SAC config with several seeds in parallel (not a unit test).

Run from the repository root:  python -m tests.run_seeds
Results: results/controllers/<case>/sac/<mode>/<reward_term>/<architecture>/<RUN>/seed_<seed>
"""
from concurrent.futures import ProcessPoolExecutor

from controllers.sac.train import SACTrainer


RUN = "confirm_v1"
SEEDS = (42, 43, 44)


def train_seed(seed):
    trainer = SACTrainer()
    trainer.config.seed = seed
    return trainer.train(trial=RUN)["score"]


if __name__ == "__main__":
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        print(dict(zip(SEEDS, pool.map(train_seed, SEEDS))))
