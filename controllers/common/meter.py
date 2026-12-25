import numpy as np

from ..normalization import ObservationScaling


class Meter:
    """Only the three BESS phases and the transformer terminal."""

    def __init__(self, case, bess):
        network = case.network
        self.nodes = [network.nodes.index(f"{bess['bus']}.{phase}") for phase in (1, 2, 3)]
        scaling = ObservationScaling.from_case(case, bess["bus"])
        self.meter = next(index for index, item in enumerate(network.elements)
                          if item.name.lower() == scaling.meter_element.lower())
        element = network.elements[self.meter]
        positions = range((scaling.meter_terminal - 1) * element.conductors, scaling.meter_terminal * element.conductors)
        by_node = {element.nodes[position]: position for position in positions}
        self.columns = [by_node[network.nodes.index(f"{bess['bus']}.{phase}")] for phase in (1, 2, 3)]
        self.rating = np.array([element.normal_amps[scaling.meter_terminal - 1]] * 3)
        self.target = next(index for index, item in enumerate(case.bess) if item.id == bess["id"])
