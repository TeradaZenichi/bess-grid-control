"""Objectives of the BESS node: one definition for training, the MPC and evaluation.

Each objective lists Torch reward terms with their weight in CHF per unit: node_cost (bill at the T4 meter,
LV side, cable losses included), throughput (kWh of cell throughput), soc_reserve (SoC above calendar_soc, per
hour), voltage (pu.h outside the case band, summed over the node phases), unbalance (%.h of VUF above vuf_max_pct
at the three-phase node buses) and branch_overload (unit.h of T4 LV loading above its rating, summed over phases).
The Torch environment computes the terms; weights and limits live in the `objective_settings` block of config.json.
The numpy penalties recompute the same quantities from raw measurements (tools.verification.evaluate_controller, OpenDSS).
"""
from itertools import combinations

import numpy as np

from .base import node_scope
from .normalization import ObservationScaling


PER_STEP = ("soc_reserve", "voltage", "unbalance", "branch_overload")  # Torch terms per step: weight x dt
TERMS = ("economic", "voltage", "unbalance", "overload")
COMBINATIONS = tuple(terms for n in range(1, len(TERMS) + 1) for terms in combinations(TERMS, n))


class Objectives:
    """Which terms each objective uses, with weights in CHF and the limits of each penalty."""

    def __init__(self, config, case, bess):
        settings, limits = config.objective_settings, case.config["voltage_limits"]
        scaling = ObservationScaling.from_case(case, bess["bus"])
        self.dt, self.bess, self.degradation = case.dt_h, bess, config.degradation
        self.v_min, self.v_max, self.vuf_max = limits["v_min_pu"], limits["v_max_pu"], settings["vuf_max_pct"]
        self.weights = settings["weights"]  # CHF per pu.h (voltage), %.h (unbalance), unit.h (overload)
        self.buses = node_scope(bess["bus"], (node.rsplit(".", 1)[0] for node in case.network.nodes))["buses"]
        self.meter = scaling.meter_element, scaling.meter_terminal

    def wear(self):
        """Battery degradation, both terms linear. Cycle wear: cycle_cost per kWh discharged from the cells, charged
        as cycle_cost / 2 per kWh of cell throughput (charge + discharge). Calendar wear: calendar_cost per kWh of
        capacity and hour, per unit of SoC above calendar_soc."""
        return {"throughput": self.degradation["cycle_cost"] / 2,
                "soc_reserve": self.degradation["calendar_cost"] * self.bess["e_cap_kwh"]}

    def economic(self):
        return {"node_cost": 1.0} | self.wear()

    def select(self, terms):
        """Torch weights for a nonempty subset of E, V, U and O."""
        result = self.economic() if "economic" in terms else {}
        return result | {"branch_overload" if k == "overload" else k: self.weights[k]
                         for k in terms if k != "economic"}

    def grid(self):
        return self.select(TERMS)

    def limits(self):
        """Limits of the MPC LP."""
        return {"v_min_pu": self.v_min, "v_max_pu": self.v_max, "vuf_max_pct": self.vuf_max}

    def scope(self, terms):
        """Torch reward scope of the BESS node for {term: CHF per unit}."""
        element, terminal = self.meter
        parameters = {"node_cost": {"meter": element, "terminal": terminal},
                      "soc_reserve": {"maximum": self.degradation["calendar_soc"]},
                      "voltage": {"v_min": self.v_min, "v_max": self.v_max},
                      "unbalance": {"maximum_pct": self.vuf_max},
                      "branch_overload": {"terminal": terminal}}
        scope = {"devices": {"bess": [self.bess["id"]]}, "buses": self.buses,
                 "weights": {term: weight * self.dt if term in PER_STEP else weight for term, weight in terms.items()},
                 "parameters": {term: parameters[term] for term in terms if term in parameters}}
        if "branch_overload" in terms:
            scope["branches"] = [element]
        return scope

    # Penalties from raw measurements (numpy, per step), to check another simulator against the Torch terms
    def bill(self, import_kw, buy, sell):
        """CHF of the T4 meter import (kW, + import) at the buy and sell prices."""
        import_kw = np.asarray(import_kw)
        return import_kw * np.where(import_kw > 0, buy, sell) * self.dt

    def voltage_excess(self, v_pu):
        """pu.h outside v_min..v_max, summed over the last axis (the node phases)."""
        v = np.asarray(v_pu)
        return ((self.v_min - v).clip(0) + (v - self.v_max).clip(0)).sum(axis=-1) * self.dt

    def vuf_excess(self, phasors):
        """%.h of VUF above vuf_max; phasors (..., buses, 3): complex phase voltages of the node buses."""
        v, a = np.asarray(phasors), np.exp(2j * np.pi / 3)
        vuf = 100 * np.abs(v[..., 0] + a**2 * v[..., 1] + a * v[..., 2]) / np.abs(v[..., 0] + a * v[..., 1] + a**2 * v[..., 2])
        return (vuf - self.vuf_max).clip(0).sum(axis=-1) * self.dt

    def overload_excess(self, loading):
        """unit.h of the T4 LV loading (fraction of its rating per phase, last axis) above 1, summed over the phases."""
        return (np.asarray(loading) - 1).clip(0).sum(axis=-1) * self.dt
