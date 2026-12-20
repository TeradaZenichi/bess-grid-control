"""Train the current SAC config with several seeds in parallel (not a unit test).

Run from the repository root:  python -m tests.run_seeds
Results: results/<case>/<objective>/sac/<RUN>/<architecture>/seed_<seed>
"""
from concurrent.futures import ProcessPoolExecutor

from controllers.sac import trainer as make_trainer


RUN = "confirm_v1"
SEEDS = (42, 43, 44)


def train_seed(seed):
    trainer = make_trainer()
    trainer.config.seed = seed
    return trainer.train(trial=RUN)["score"]


if __name__ == "__main__":
    with ProcessPoolExecutor(len(SEEDS)) as pool:
        print(dict(zip(SEEDS, pool.map(train_seed, SEEDS))))
