"""Direct TD3: deterministic actor and twin critics (Fujimoto et al. 2018); same specialists and collection as SAC.

API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/td3/<run>/<architecture>/seed_<n>.
Train or Optuna: python -c "from controllers import td3; td3.main()"
"""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy


STUDY = "td3_v2"  # Optuna study; new name whenever the search space changes


class Config(AgentConfig):
    KIND = "td3"


def trainer(settings=None):
    """Economic dispatch or per-phase grid control."""
    from .node_cost import NodeCostTD3
    from .unbalance import UnbalanceTD3
    config = Config(settings)
    return NodeCostTD3(config) if config.objectives == ("economic",) else UnbalanceTD3(config)


def main(optuna=False, study=STUDY, settings=None):
    """One training run, or a worker of the Optuna study `study` (start the first terminal, wait for the training
    bar, then the others)."""
    if optuna:
        from ..common.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path):
    """Deterministic actor of a saved run (actor.pt) with the physical dispatch of its collector."""
    return load_policy(path, trainer)
