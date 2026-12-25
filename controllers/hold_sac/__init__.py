"""Direct SAC for the grid terms with the charge held near 50 %: a rule sets the net power (controllers.rules.hold_power),
the actor moves power between the phases (zero sum) and sets Q.

API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/hold_sac/<run>/<architecture>/seed_<n>.
Train or Optuna: python -c "from controllers import hold_sac; hold_sac.main()"
"""
from ..common.config import AgentConfig
from ..common.policy import policy as load_policy


OBJECTIVES = ("voltage", "unbalance", "overload")
STUDY = "hold_sac_v1"  # Optuna study; new name whenever the search space changes


class Config(AgentConfig):
    KIND = "hold_sac"
    DEFAULTS = {"objectives": OBJECTIVES}


def trainer(settings=None):
    """Any combination of the grid terms."""
    from .hold import HoldSAC
    return HoldSAC(Config(settings))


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
