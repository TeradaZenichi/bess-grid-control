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
    """TD3 trainer of the configured reward term: its specialist, or the generic trainer."""
    from .all import AllTD3
    from .node_cost import NodeCostTD3
    from .train import TD3Trainer
    from .unbalance import UnbalanceTD3
    config = Config(settings)
    specialists = {"node_cost": NodeCostTD3, "unbalance": UnbalanceTD3, "all": AllTD3}
    return specialists.get(config.reward_term, TD3Trainer)(config)


def main(optuna=False, study=STUDY):
    """One training run, or a worker of the Optuna study `study` (start the first terminal, wait for the training
    bar, then the others)."""
    if optuna:
        from ..sac.hpo import optimize
        return optimize(Config(), trainer, study)
    return trainer().train()


def policy(path):
    """Deterministic actor of a saved run (actor.pt) with the physical dispatch of its collector."""
    return sac_policy(path, trainer)
