"""Find the fastest SAC training settings on this machine.

Run with `python -m tools.benchmark_sac`. Edit the constants below to change the grid.
Part 1 times one environment step and one SAC update on each device, which shows whether
the environment or the networks benefit from the GPU, and estimates the full default run
(104 episodes) for each `update_every`. Part 2 runs short trainings with a fixed seed for
every combination and confirms those times end to end. Their validation score is only a
sanity check (finite, similar across settings); short runs are too short to rank settings.
Results go to `results/benchmarks/sac/<timestamp>/`.
"""
from datetime import datetime
import csv
import json
from pathlib import Path
import platform
from time import perf_counter
from unittest.mock import patch

import torch

from controllers.base import Config as BaseConfig
from controllers.sac import Config
from controllers.sac.observation import FEATURE_NAMES
from controllers.sac.torch_collection import TorchCollector
from controllers.sac.torch_replay import TorchReplayPool
from controllers.sac.train import SACTrainer


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/benchmarks/sac" / datetime.now().strftime("%Y%m%d_%H%M%S")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
CPU_THREADS = [4, 8]
UPDATE_EVERY = [1, 4, 13]
WINDOW_STEPS = 300        # steps per training window in part 2 (full windows have ~2300)
CYCLES = 2                # passes over the 13 training windows in part 2
REPEATS = 50              # timed repetitions per component in part 1


def machine():
    info = {"cpu": platform.processor(), "torch": torch.__version__, "cuda": torch.version.cuda}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def output_path(config, trial):
    return BaseConfig.output_path(config, trial, root=OUTPUT / "runs")


def timed(function, device):
    function()
    if device == "cuda":
        torch.cuda.synchronize()
    started = perf_counter()
    for _ in range(REPEATS):
        function()
    if device == "cuda":
        torch.cuda.synchronize()
    return (perf_counter() - started) / REPEATS * 1000


def components(device, threads):
    """Milliseconds for one batched environment step (13 lanes) and one SAC update."""
    trainer = SACTrainer(Config({"device": device, "cpu_threads": threads, "num_training_episodes": 0}))
    with patch.object(Config, "output_path", output_path):
        trainer.train(trial=f"components_{device}_{threads}")
    config, lanes = trainer.config, len(trainer.episodes)
    scopes = {config.bess_id: {"devices": {"bess": [config.bess_id]}, "buses": [trainer.bess["bus"]],
                               "weights": {config.reward_term: 1.0}}}
    collector = TorchCollector(trainer, lanes, scopes)
    replay = TorchReplayPool(config, len(FEATURE_NAMES), trainer.actions.action_space.shape[0], lanes,
                             device=trainer.device)
    states = collector.reset(dict(enumerate(trainer.episodes)))

    def step():
        nonlocal states
        ids = list(states)
        actions = trainer.sample(states, total=config.warmup_steps)
        for lane, action, (state, reward, _, _) in zip(ids, actions, collector.step(ids, actions)):
            replay[lane].add(states[lane], action, reward, state, False, False)
            states[lane] = state

    for _ in range(config.batch_size // lanes + 1):
        step()
    batch = replay.sample([len(buffer) for buffer in replay])
    env_ms, update_ms = timed(step, device), timed(lambda: trainer.update(batch), device)
    # The full run takes one loop per step of the longest lane and one update per `update_every` transitions.
    config.num_training_episodes = Config().num_training_episodes
    queues = trainer.episode_queues(lanes)
    loops = max(sum(window["episode_steps"] - 1 for window in queue) for queue in queues)
    transitions = sum(window["episode_steps"] - 1 for queue in queues for window in queue)
    row = {"device": device, "cpu_threads": threads, "env_step_ms": env_ms, "update_ms": update_ms}
    for every in UPDATE_EVERY:
        updates = (transitions - config.learning_starts) // every
        row[f"full_run_hours_update_every_{every}"] = (loops * env_ms + updates * update_ms) / 3.6e6
    return row


def training(device, threads, update_every):
    """A short fixed-seed training run with full validation weeks."""
    trainer = SACTrainer(Config({"device": device, "cpu_threads": threads, "update_every": update_every,
                                 "num_training_episodes": CYCLES * 13}))
    trainer.episodes = [window | {"episode_steps": WINDOW_STEPS} for window in trainer.episodes]
    with patch.object(Config, "output_path", output_path):
        result = trainer.train(trial=f"train_{device}_{threads}_{update_every}")
    rows = [json.loads(line) for line in (Path(result["output_path"]) / "training.jsonl").read_text().splitlines()]
    transitions, updates = rows[-1]["total_steps"], sum(row["updates"] for row in rows)
    seconds = result["elapsed_seconds"] - result["validation_wait_seconds"]
    return {"device": device, "cpu_threads": threads, "update_every": update_every, "training_seconds": seconds,
            "validation_wait_seconds": result["validation_wait_seconds"], "transitions": transitions,
            "updates": updates, "transitions_per_second": transitions / seconds,
            "updates_per_second": updates / seconds, "score": result["score"]}


def save(name, rows):
    with (OUTPUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{name}")
    for row in rows:
        print("  " + "  ".join(f"{key}={value:.4g}" if isinstance(value, float) else f"{key}={value}"
                               for key, value in row.items()))


def main():
    OUTPUT.mkdir(parents=True)
    (OUTPUT / "machine.json").write_text(json.dumps(machine(), indent=2), encoding="utf-8")
    print(machine())
    save("components.csv", [components(device, threads) for device in DEVICES for threads in CPU_THREADS])
    save("training.csv", [training(device, threads, update_every) for device in DEVICES
                          for threads in CPU_THREADS for update_every in UPDATE_EVERY])
    print(f"\nSaved to {OUTPUT}")


if __name__ == "__main__":
    main()
