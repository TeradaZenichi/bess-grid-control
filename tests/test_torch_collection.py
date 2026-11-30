import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from controllers.base import Config as BaseConfig
from controllers.sac import Config
from controllers.sac.replay import ReplayBuffer
from controllers.sac.torch_replay import TorchReplayBuffer, TorchReplayPool
from controllers.sac.train import SACTrainer


class TensorReplayTest(unittest.TestCase):
    def test_pooled_draws_preserve_lane_history_and_wrapped_indices(self):
        config = SimpleNamespace(replay_buffer_size=13, nsteps=2, gamma=0.9, history_steps=3,
                                 flatten=False, batch_size=4, seed=1)

        def state(value):
            return {"history": torch.full((3, 2), float(value))}

        pool = TorchReplayPool(config, state(0), 1, 3, device="cpu")
        for lane, length in ((1, 10), (2, 5)):
            for step in range(length):
                value = lane * 100 + step
                pool[lane].add(state(value), torch.zeros(1), value, state(value + 1),
                               False, step % 4 == 0)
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

    def test_matches_reference_rolling_history_and_nstep(self):
        for flatten in (False, True):
            config = SimpleNamespace(replay_buffer_size=4, nsteps=2, gamma=0.9, history_steps=3,
                                     flatten=flatten, batch_size=3, seed=1)

            def state(value):
                history = np.full((3, 2), value, dtype=np.float32)
                mask = np.ones(3, dtype=bool)
                return np.concatenate((history.ravel(), mask)) if flatten else {"history": history, "mask": mask}

            ref = ReplayBuffer(config, state(0), 1)
            dut = TorchReplayBuffer(config, state(0), 1, device="cpu")
            for index in range(8):
                truncated = index == 4
                terminated = index == 7
                current, following = state(index), None if terminated else state(index + 1)
                action = np.array([index / 10], dtype=np.float32)
                ref.add(current, action, 1.0 + index, following, terminated, truncated)
                tensor_current = ({k: torch.from_numpy(v) for k, v in current.items()}
                                  if isinstance(current, dict) else torch.from_numpy(current))
                if isinstance(following, dict):
                    tensor_next = {k: torch.from_numpy(v) for k, v in following.items()}
                else:
                    tensor_next = torch.from_numpy(following) if following is not None else None
                dut.add(tensor_current, torch.from_numpy(action), 1.0 + index, tensor_next, terminated, truncated)
            self.assertEqual(len(ref), len(dut))
            indices = np.array([4, 5, 6, 7])
            ref.rng = SimpleNamespace(integers=lambda *args, **kwargs: indices)
            actual, expected = dut._sample_indices(torch.from_numpy(indices)), ref.sample()
            torch.testing.assert_close(actual, expected)


@unittest.skipUnless(importlib.util.find_spec("powerflow_torch_environment"),
                     "Install the independent Torch checkout to test SAC collection")
class TorchCollectionTest(unittest.TestCase):
    def test_vector_training_preserves_interaction_and_update_counts(self):
        from controllers.sac.collection import Collector
        from controllers.sac.torch_collection import TorchCollector

        for architecture, mode in (("mlp", "p_soc"), ("gru", "per_phase")):
            with self.subTest(architecture=architecture, mode=mode):
                trainer = SACTrainer(Config({"environment": "torch", "num_envs": 2, "action_mode": mode,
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
                self.assertEqual(result["evaluation"]["monthly"][0]["steps"], 2)
                self.assertEqual(trainer.env.eval.__class__.__module__, "opendss_environment.microgrid_env")
                self.assertEqual(trainer.replay.device.type, "cpu")

                ref = Collector(trainer.env.train, trainer.observations, trainer.actions, trainer.config)
                vector = TorchCollector(trainer, 2, trainer.env.train.reward_function.controllers)
                windows = dict(enumerate(trainer.episodes))
                first = vector.reset(windows)[0]
                expected = ref.reset(windows[0])

                def compare(actual, expected):
                    if isinstance(expected, dict):
                        expected = {key: torch.as_tensor(value) for key, value in expected.items()}
                    else:
                        expected = torch.as_tensor(expected)
                    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=0)

                compare(first, expected)
                commands = torch.full((2, result["action_size"]), 0.2)
                after, reward, ended, truncated = vector.step([0, 1], commands)[0]
                expected, expected_reward, expected_end, expected_truncated = ref.step(commands[0].numpy())
                compare(after, expected)
                self.assertAlmostEqual(reward.item(), expected_reward, places=3)
                self.assertEqual((ended, truncated), (expected_end, expected_truncated))
