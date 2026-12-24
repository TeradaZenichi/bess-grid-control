"""Temporary Windows measurements. Run python pilot_dell.py from the repository root."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import ctypes
from datetime import datetime
from importlib import import_module
import json
import os
from pathlib import Path
from shutil import copytree
from time import perf_counter


SEED = 41
THREADS = 3
WORKERS = 3
MIN_FREE_GIB = 4
WAVES = ({"sac": 39, "td3": 39, "ppo": 156},
         {"residual_sac": 78, "residual_td3": 78, "residual_ppo": 156})


def check_memory():
    """Check available physical memory before loading Torch."""
    status = (ctypes.c_uint64 * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise ctypes.WinError()
    free = status[2] / 2**30
    print(f"Available RAM: {free:.2f} GiB of {status[1] / 2**30:.2f} GiB", flush=True)
    if free < MIN_FREE_GIB:
        raise SystemExit(f"Pilots not started. Free at least {MIN_FREE_GIB} GiB of RAM in total.")


def peak_mib():
    """Windows peak working set of this process."""
    class Counters(ctypes.Structure):
        _fields_ = [("size", ctypes.c_uint32), ("faults", ctypes.c_uint32), ("peak", ctypes.c_size_t),
                    ("rest", ctypes.c_size_t * 7)]

    counters = Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), ctypes.sizeof(counters)):
        raise ctypes.WinError()
    return round(counters.peak / 2**20, 1)


def measure(label, episodes, folder, short=False, options=None):
    """Train one policy and time only fresh validations, including checkpoint writes."""
    name = label.split("-")[0]
    settings = dict(variant="cmdp") if name.startswith("residual") else dict(objectives=("economic",))
    settings.update(options or {})
    if short:
        episodes = 2
        settings.update(warmup_steps=1, learning_starts=2, rollout_steps=2, epochs=2, batch_size=2)
    trainer = import_module("controllers." + name).trainer(dict(
        settings, seed=SEED, architecture="mlp", cpu_threads=THREADS, num_training_episodes=episodes))
    if short:
        trainer.episodes = [w | {"episode_steps": n} for w, n in zip(trainer.episodes, (5, 3))]
        trainer.validation = [trainer.validation[0] | {"episode_steps": 2}]

    if options is not None and name in ("sac", "td3", "residual_td3"):  # agents the diagnostics know
        from pilot_round2 import instrument
        instrument(trainer)
    validate, curve = trainer._validate, []

    def timed(output, actor, critic, episode, training_steps):
        start = perf_counter()
        row = validate(output, actor, critic, episode, training_steps)
        cost = sum(month["adjusted_cost"] for month in row["monthly"])
        curve.append(dict(episode=episode, steps=training_steps, elapsed_s=perf_counter() - started,
                          validation_s=perf_counter() - start, score=row["score"], cost_chf=cost,
                          gap=row.get("voltage_budget_gap"), feasible=row.get("feasible")))
        print(f"{label} {episode}/{episodes} | {training_steps} steps | score {row['score']:.6g}", flush=True)
        return row

    trainer._validate = timed
    started = perf_counter()
    result = trainer.train(trial=folder.name if options is None else f"{folder.name}_{label}")
    peak = peak_mib()
    run = copytree(result["output_path"], folder / label)
    with (run / "curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=curve[0])
        writer.writeheader()
        writer.writerows(curve)
    last = json.loads((run / "training.jsonl").read_text().splitlines()[-1])
    best = max(curve, key=lambda row: row["score"])
    return dict(controller=label, seed=SEED, episodes=episodes, lanes=result["num_envs"],
                steps=last["total_steps"], updates=last["total_updates"], actor_updates=last["actor_updates"],
                critic_updates=last["critic_updates"], elapsed_s=result["elapsed_seconds"],
                steps_per_s=last["total_steps"] / result["elapsed_seconds"], peak_mib=peak,
                validations=len(curve), validation_s=sum(row["validation_s"] for row in curve),
                wait_s=result["validation_wait_seconds"], best_step=best["steps"], best_elapsed_s=best["elapsed_s"],
                best_cost_chf=best["cost_chf"], best_score=best["score"], best_gap=best["gap"],
                feasible_fraction=sum(row["feasible"] for row in curve) / len(curve) if best["gap"] is not None else None)


def main(waves=WAVES, short=False, options=None):
    """Warm the shared T4 cache once, then start fresh workers for each wave."""
    check_memory()
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import torch
    from controllers import mpc
    from controllers.base import shared_case
    from controllers.mpc.replay import meter_series

    folder = Path("results/pilots") / datetime.now().strftime("smoke_%Y%m%d_%H%M%S" if short else "pilot_%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    print(folder.resolve(), flush=True)
    torch.set_num_threads(THREADS)
    config = mpc.Config()
    case = shared_case(config.case_path)
    meter_series(case, next(b.config for b in case.bess if b.id == config.bess_id))
    with (folder / "summary.csv").open("w", newline="") as stream:
        for wave in waves:
            print("Starting", *wave, flush=True)
            with ProcessPoolExecutor(max_workers=WORKERS) as pool:
                jobs = [pool.submit(measure, name, n, folder, short, options[name] if options else None)
                        for name, n in wave.items()]
                for job in as_completed(jobs):
                    row = job.result()
                    if not stream.tell():
                        writer = csv.DictWriter(stream, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    print(f"{row['controller']} finished in {row['elapsed_s'] / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
