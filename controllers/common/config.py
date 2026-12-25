from pathlib import Path

from ..base import Config as ControllerConfig
from ..objectives import TERMS
from .architectures import ARCHITECTURES


FOLDER = Path(__file__).parent


class AgentConfig(ControllerConfig):
    DEFAULTS = {}

    def __init__(self, settings=None, architecture_settings=None):
        common = ControllerConfig.controller(self.KIND, self.DEFAULTS | (settings or {}))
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


class ResidualConfig(AgentConfig):
    DEFAULTS = {"objectives": TERMS}

    def __init__(self, settings=None, architecture_settings=None):
        super().__init__(settings, architecture_settings)
        if getattr(self, "action_mode", None) == "radial" and "economic" not in self.objectives:  # older checkpoints
            if self.objectives == ("unbalance",) and self.variant != "residual":
                self.objectives = ("voltage", "unbalance")
            self.objectives = ("economic", *self.objectives)
            if self.variant == "residual":
                self.variant = "fixed"
        if self.variant == "cmdp" and "voltage" not in self.objectives:
            raise ValueError("cmdp requires voltage in objectives")
