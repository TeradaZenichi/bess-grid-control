"""Direct PPO: on-policy clipped updates with GAE (Schulman et al. 2017); same specialists, lanes and validation as SAC.

API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/ppo/<run>/<architecture>/seed_<n>.
Train or Optuna: python -c "from controllers import ppo; ppo.main()"
"""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy


STUDY = "ppo_v1"  # Optuna study; new name whenever the search space in PPOTrainer.hpo changes


class Config(AgentConfig):
    KIND = "ppo"


def trainer(settings=None):
    """Economic dispatch or per-phase grid control."""
    from .node_cost import NodeCostPPO
    from .unbalance import UnbalancePPO
    config = Config(settings)
    return NodeCostPPO(config) if config.objectives == ("economic",) else UnbalancePPO(config)


def main(optuna=False, study=STUDY, settings=None):
    """One training run, or a worker of the Optuna study `study` (start the first terminal, wait for the training
    bar, then the others)."""
    if optuna:
        from ..common.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path):
    """Mean action of a saved run (actor.pt) with the physical dispatch of its collector."""
    return load_policy(path, trainer)
