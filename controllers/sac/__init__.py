"""Direct SAC: the actor sets the per-phase BESS power itself; economic or per-phase dispatch.

API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/sac/<run>/<architecture>/seed_<n>.
Train or Optuna: python -c "from controllers import sac; sac.main()"
"""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy


STUDY = "sac_v2"  # Optuna study; new name whenever the search space in Trainer.hpo changes


class Config(AgentConfig):
    KIND = "sac"


def trainer(settings=None):
    """Economic dispatch or per-phase grid control."""
    from .node_cost import NodeCostSAC
    from .unbalance import UnbalanceSAC
    config = Config(settings)
    return NodeCostSAC(config) if config.objectives == ("economic",) else UnbalanceSAC(config)


def main(optuna=False, study=STUDY, settings=None):
    """One training run, or a worker of the Optuna study `study` (start the first terminal, wait for the training
    bar, then the others)."""
    if optuna:
        from ..common.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path, factory=trainer):
    return load_policy(path, factory)
