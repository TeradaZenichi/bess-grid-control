import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from controllers.base import Config as BaseConfig
from controllers.sac import Config
from controllers.sac.torch_replay import TorchReplayPool
from controllers.sac.train import SACTrainer


class TensorReplayTest(unittest.TestCase):
    def test_pooled_draws_preserve_lane_history_and_wrapped_indices(self):
        config = SimpleNamespace(replay_buffer_size=13, nsteps=2, gamma=0.9, history_steps=3,
                                 flatten=False, batch_size=4, seed=1)

        def state(value):
            return {"history": torch.full((3, 2), float(value))}

        pool = TorchReplayPool(config, 2, 1, 3, device="cpu")
        for lane, length in ((1, 10), (2, 5)):
            for step in range(length):
                value = lane * 100 + step
                pool[lane].add(state(value), torch.zeros(1), value, state(value + 1), False, step % 4 == 0)
        counts = [len(buffer) for buffer in pool]
        draws = torch.tensor([0, counts[1], counts[1] - 1, sum(counts) - 1])
        mixed = pool._sample_indices(draws, counts)
        for position, (lane, offset) in enumerate(((1, 0), (2, 0), (1, counts[1] - 1), (2, counts[2] - 1))):
            buffer = pool[lane]
            index = max(0, buffer.total - buffer.capacity) + offset
            expected = buffer._sample_indices(torch.tensor([index]))
            for key, value in expected.items():
                if isinstance(value, dict):
                    torch.testing.assert_close({k: v[position:position + 1] for k, v in mixed[key].items()}, value)
                else:
                    torch.testing.assert_close(mixed[key][position:position + 1], value)


class TorchCollectionTest(unittest.TestCase):
    def test_vector_training_preserves_interaction_and_update_counts(self):
        for architecture, mode in (("mlp", "p_soc"), ("gru", "per_phase")):
            with self.subTest(architecture=architecture, mode=mode):
                trainer = SACTrainer(Config({"num_envs": 2, "action_mode": mode,
                                             "architecture": architecture, "num_training_episodes": 2,
                                             "batch_size": 2, "warmup_steps": 1, "learning_starts": 2,
                                             "update_every": 2, "cpu_threads": 1}))
                trainer.episodes = [window | {"episode_steps": steps} for window, steps in zip(trainer.episodes, (5, 3))]
                trainer.validation = [trainer.validation[0] | {"episode_steps": 2}]
                with TemporaryDirectory() as directory, patch.object(Config, "output_path",
                        lambda config, trial: BaseConfig.output_path(config, trial, root=directory)):
                    result = trainer.train()
                    path = Path(result["output_path"]) / "training.jsonl"
                    rows = [json.loads(line) for line in path.read_text().splitlines()]
                self.assertEqual(sorted(row["steps"] for row in rows), [2, 4])
                self.assertEqual(sum(row["updates"] for row in rows), 3)
                self.assertEqual(rows[-1]["total_steps"], 6)
                self.assertEqual(result["status"], "trained")
                self.assertEqual(result["action_size"], 1 if mode == "p_soc" else 6)
                self.assertEqual(result["evaluation"]["monthly"][0]["steps"], 2)
                self.assertEqual(trainer.replay.first.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
