"""Shared configuration, case loading, node scope and result paths."""
from copy import deepcopy
from functools import cache
import json
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
FOLDER = Path(__file__).parent


def case_folder(case_path, root=None):
    """results/<case>, with the case named after its data folder (data/switzerland/5bus -> switzerland_5bus)."""
    case = Path(case_path).resolve().parent
    case = case.relative_to(ROOT) if case.is_relative_to(ROOT) else case
    name = "_".join(case.parts[1:]) if case.parts[:1] == ("data",) else case.name
    return (Path(root) if root is not None else ROOT / "results") / name


def shared_case(case_path):
    """The Torch case at case_path, read once per process (a frozen object shared by every caller)."""
    return _case(str(Path(case_path).resolve()))


@cache
def _case(path):
    from powerflow_torch_environment import load_case
    return load_case(path)


CACHE_VERSION = "v4"  # one-minute EV reading before the action (v3: a full car read as charging at full power)


def cache_folder(case_path):
    """results/<case>/cache/<CACHE_VERSION>: readers and writers of one code version (older caches are kept)."""
    return case_folder(case_path) / "cache" / CACHE_VERSION


def node_scope(bess_bus, buses):
    """Bus aggregate for the simulator. The collector settles the physical meter including feeder losses.

    Buses of a node share the prefix of the busbar (bus_004_lv, bus_004_f1n1, ...).
    """
    prefix = bess_bus.removesuffix("_lv") + "_"
    feeders = sorted(bus for bus in set(buses) if bus != bess_bus and bus.startswith(prefix))
    return {"buses": [bess_bus, *feeders], "weights": {"node_cost": 1.0},
            "parameters": {"node_cost": {"aggregate": True}}}


class Config(SimpleNamespace):
    """JSON values with shared controller settings and reproducible run paths."""

    def __init__(self, path, settings=None):
        super().__init__(**(json.loads(Path(path).read_text(encoding="utf-8")) | deepcopy(settings or {})))
        if hasattr(self, "objectives"):
            self.objectives = tuple(self.objectives)
        if hasattr(self, "case_path"):
            self.case_path = str((ROOT / self.case_path).resolve())

    @classmethod
    def controller(cls, controller_type=None, settings=None):
        common = cls(FOLDER / "config.json")
        kind = controller_type or common.controller_type
        return cls(FOLDER / kind / "config.json",
                   vars(common) | (settings or {}) | {"controller_type": kind})

    def bess(self, data):
        return next(device for device in data["devices"]["bess"] if device["id"] == self.bess_id)

    def output_path(self, trial, root=None):
        """results/<case>/<objective>/<controller>/<run>[/<architecture>]/seed_<seed>."""
        folder = case_folder(self.case_path, root) / "_".join(self.objectives) / self.controller_type / trial
        if self.controller_type.split("_")[0] in ("sac", "td3", "ppo", "hold", "analytic"):  # direct agents compare architectures; residual ones do not
            folder /= self.architecture
        return folder / f"seed_{self.seed}"
