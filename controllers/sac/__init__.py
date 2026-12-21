"""Direct SAC: the actor sets the per-phase BESS power itself; economic or per-phase dispatch.

API: Config(settings), trainer(settings), main(optuna, study) and policy(path) -> act(measurements) -> (lanes, 3, 2)
kW/kvar per phase.
Results: results/<case>/<objective>/sac/<run>/<architecture>/seed_<n>.
Train or Optuna: python -c "from controllers import sac; sac.main()"
"""
from pathlib import Path

from ..base import Config as ControllerConfig
from .architectures import ARCHITECTURES


FOLDER = Path(__file__).parent
STUDY = "sac_v2"  # Optuna study; new name whenever the search space in SACTrainer.hpo changes


class Config(ControllerConfig):
    def __init__(self, settings=None, architecture_settings=None):
        common = ControllerConfig.controller("sac", settings)
        super().__init__(FOLDER / "architectures" / common.architecture / "config.json",
                         vars(common) | (architecture_settings or {}))

    def __setattr__(self, name, value):
        if name == "architecture" and value != self.architecture:
            self.__dict__.update(vars(ControllerConfig(FOLDER / "architectures" / value / "config.json")))
        super().__setattr__(name, value)

    @property
    def network(self):
        return ARCHITECTURES[self.architecture]

    @property
    def flatten(self):
        return self.network.flatten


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
        from .hpo import optimize
        return optimize(Config(settings), lambda: trainer(settings), study)
    return trainer(settings).train()


def policy(path, factory=trainer):
    """Deterministic actor of a saved run (actor.pt) with the physical dispatch of its collector."""
    import torch
    from .torch_collection import stack_states
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    settings = checkpoint["settings"]
    if "reward_term" in settings:  # checkpoints saved before tuple objectives
        from ..objectives import TERMS
        name = settings.pop("reward_term")
        settings["objective_settings"] = settings["objectives"]
        settings["objectives"] = {"node_cost": ("economic",), "all": TERMS}.get(name, tuple(name.split("_")))
    specialist = factory(settings)
    _, _, scopes = specialist.prepare()
    specialist.actor.load_state_dict(checkpoint["actor"])
    specialist.actor.eval()

    @torch.no_grad()
    def act(m):
        obs = m["obs"]
        if act.collector is None:
            act.collector = specialist.COLLECTOR(specialist, len(obs.index), scopes)
        collector = act.collector
        collector.encode(obs, obs.active, loads=m["forecast"][obs.active.numpy()])
        lanes = obs.active.nonzero().flatten()
        action = specialist.actor.deterministic_action(stack_states(collector._states(lanes.tolist()).values()))
        dispatch = collector.dispatch(lanes, action, obs)
        return dispatch[:, collector.target].numpy() * collector.env.base_kva
    act.specialist, act.collector = specialist, None
    return act
