"""Direct TD3: the SAC agent with a deterministic actor (Fujimoto et al. 2018); same specialists and collection as SAC.

API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/td3/<run>/<architecture>/seed_<n>.
Train or Optuna: python -c "from controllers import td3; td3.main()"
"""
from ..base import Config as ControllerConfig
from ..sac import FOLDER as SAC_FOLDER, Config as SACConfig, policy as sac_policy


STUDY = "td3_v2"  # Optuna study; new name whenever the search space changes


class Config(SACConfig):
    def __init__(self, settings=None, architecture_settings=None):
        common = ControllerConfig.controller("td3", settings)
        ControllerConfig.__init__(self, SAC_FOLDER / "architectures" / common.architecture / "config.json",
                                  vars(common) | (architecture_settings or {}))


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
        from ..sac.hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path):
    """Deterministic actor of a saved run (actor.pt) with the physical dispatch of its collector."""
    return sac_policy(path, trainer)
