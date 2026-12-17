from pathlib import Path
import unittest

import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from controllers.base import node_scope, shared_case


ROOT = Path(__file__).resolve().parents[1]


class NodeScopeTest(unittest.TestCase):
    def test_node_meter_covers_the_feeders_and_settles_once(self):
        case = shared_case(ROOT / "data/switzerland/5bus_v3/config.json")
        scope = node_scope("bus_004_lv", (node.rsplit(".", 1)[0] for node in case.network.nodes))
        self.assertEqual(scope["buses"], ["bus_004_lv", "bus_004_f1n1", "bus_004_f1n2", "bus_004_f2n1", "bus_004_f2n2"])
        split = scope | {"parameters": {}}
        env = MicrogridEnv(case, num_envs=1, device="cpu", dtype=torch.float64,
                           controllers={"node": {"devices": {"bess": ["b1"]}} | scope,
                                        "split": {"devices": {"bess": ["b1"]}} | split})
        env.reset(start_step=[15500], episode_steps=[96])  # a June day: houses import at night, export at noon
        node = split = 0.0
        for _ in range(96):
            _, _, _, _, info = env.step(TensorAction(), full_info=False)
            node += float(info["rewards"]["terms"]["node"]["node_cost"][0])
            split += float(info["rewards"]["terms"]["split"]["node_cost"][0])
        self.assertLess(node, -1.0)  # the idle node has a bill: the houses are in the scope
        self.assertGreater(node, split)  # one meter nets exports against imports


if __name__ == "__main__":
    unittest.main()
