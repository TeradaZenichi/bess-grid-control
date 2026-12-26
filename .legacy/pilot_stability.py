"""J1 stability pilots. From the repository root: python .legacy/pilot_stability.py"""
import csv
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUTPUT = ROOT / "results" / "pilot_stability"
WORKERS, THREADS, FREE_GIB = 3, 3, 2.
GRID = ("voltage", "unbalance", "overload")
ALL = ("economic", *GRID)
JOBS = {}
for seed in (41, 40, 39):
    for kind in ("analytic", "residual_analytic", "hold_analytic", "sac", "td3", "ppo"):
        if seed == 39 and kind in ("sac", "td3", "ppo"):
            continue
        settings = dict(seed=seed, cpu_threads=THREADS, objectives=GRID if kind == "hold_analytic" else ALL,
                        num_training_episodes=160 if kind == "ppo" else 40)
        if kind in ("analytic", "sac", "td3", "ppo"):
            settings.update(action_mode="structured", loss_reserve=True)
        JOBS[f"{kind}_s{seed}"] = kind, settings
        if kind == "analytic":
            JOBS[f"analytic_off_s{seed}"] = kind, settings | dict(loss_reserve=False)


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score(package, path, trainer):
    """Same validation windows for every policy, including the last checkpoint."""
    from tools import compare_grid
    act = package.policy(path)
    low = 0

    def policy(m):
        nonlocal low
        low += int((m["soc"] < trainer.bess["soc_min_frac"] + .01).sum())
        command = act(m)
        policy.base = getattr(act, "base", command[..., 0].sum(1))
        return command

    with patch.object(compare_grid, "policy", return_value=policy):
        rows = compare_grid.evaluate(path.stem, trainer.case, trainer.config, trainer.bess, trainer.validation)
    cost, v, u, o, steps = (sum(row[k] for row in rows) for k in
                           ("cost", "voltage_excess_pu_h", "vuf_excess_pct_h", "overload_frac_h", "steps"))
    weights = trainer.objectives.weights
    grid = v * weights["voltage"] + u * weights["unbalance"] + o * weights["overload"]
    return dict(cost=cost, voltage=v, unbalance=u, overload=o, grid=grid, total=cost + grid, low_pct=100 * low / steps)


def run(name, folder, short=False):
    started = perf_counter()
    import torch
    from tools.compare_grid import LEARNED
    kind, settings = JOBS[name]
    package = LEARNED[kind]
    if short:
        settings = settings | dict(num_training_episodes=13, warmup_steps=0, learning_starts=40)
    trainer = package.trainer(settings)
    if short:
        trainer.episodes = [w | dict(episode_steps=13) for w in trainer.episodes]
        trainer.validation = [w | dict(episode_steps=8) for w in trainer.validation]
    curve, validate = [], trainer._validate

    def record(*args):
        row = validate(*args)
        curve.append({key: row[key] for key in ("episode", "training_steps", "score")})
        write(folder / "curve.csv", curve)
        return row

    # _reuse also writes validation.jsonl. Count only fresh evaluations.
    trainer._validate = record
    tag = "short" if short else "pilot"
    result = trainer.train(trial=f"stability_{tag}_{name}_{datetime.now():%Y%m%d_%H%M%S_%f}")
    last = trainer.checkpoint.with_name("last.pt")
    torch.save(dict(actor=trainer.actor.state_dict(), settings=vars(trainer.config)), last)
    best = score(package, trainer.checkpoint, trainer)
    final = score(package, last, trainer)
    row = dict(job=name, seed=settings["seed"], minutes=(perf_counter()-started)/60,
               train_minutes=result["elapsed_seconds"]/60, best_step=result["evaluation"]["training_steps"],
               evaluations=len(curve), score_drop=result["score"]-curve[-1]["score"],
               grid_change=final["grid"]-best["grid"], cost_change=final["cost"]-best["cost"],
               **{f"{stage}_{k}": v for stage, data in (("best", best), ("last", final)) for k, v in data.items()},
               path=result["output_path"])
    print(row, flush=True)
    temp = folder / "row.tmp"
    temp.write_text(json.dumps(row, indent=2, allow_nan=False))
    temp.replace(folder / "row.json")


def summary(root):
    rows = {name: json.loads((root / name / "row.json").read_text()) for name in JOBS
            if (root / name / "row.json").exists()}
    if rows:
        write(root / "summary.csv", list(rows.values()))
    pairs = []
    for seed in (41, 40, 39):
        on, off = rows.get(f"analytic_s{seed}"), rows.get(f"analytic_off_s{seed}")
        if on and off:
            pairs.append(dict(seed=seed, **{k: on[k]-off[k] for k in on
                                          if k.startswith(("best_", "last_")) and k != "best_step"}))
    if pairs:
        write(root / "reserve_on_minus_off.csv", pairs)
    return rows


def free_gib():
    memory = (ctypes.c_ulonglong * 8)()
    memory[0] = ctypes.sizeof(memory)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(memory)
    return memory[2] / 2**30


def main(short=False):
    root = OUTPUT / "short" if short else OUTPUT
    jobs = [name for name in JOBS if not short or name.endswith("_s41")]
    done = summary(root)
    waiting = [name for name in jobs if name not in done]
    running, failed = {}, []
    env = os.environ | dict(TQDM_DISABLE="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    print(f"{len(waiting)} pending, {WORKERS} workers x {THREADS} threads, {free_gib():.1f} GiB free", flush=True)
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        while waiting or running:
            for name in list(running):
                if running[name].poll() is None:
                    continue
                code = running.pop(name).returncode
                if code:
                    failed.append(name)
                    print(f"FAILED {name}, see {root / name / 'log.txt'}", flush=True)
                else:
                    row = summary(root)[name]
                    print(f"{name} {row['minutes']:.1f} min, grid {row['best_grid']:.1f} -> {row['last_grid']:.1f}", flush=True)
            if waiting and len(running) < WORKERS and free_gib() >= FREE_GIB:
                name = waiting.pop(0)
                folder = root / name
                folder.mkdir(parents=True, exist_ok=True)
                print(f"{datetime.now():%H:%M} starting {name}, {free_gib():.1f} GiB free", flush=True)
                with (folder / "log.txt").open("a") as log:
                    running[name] = subprocess.Popen([sys.executable, __file__, name, str(folder)], cwd=ROOT,
                                                     env=env, stdout=log, stderr=subprocess.STDOUT)
                sleep(30)
            elif waiting or running:
                if not running:
                    print(f"Waiting for {FREE_GIB} GiB free", flush=True)
                sleep(30 if not running else 5)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    if failed:
        raise SystemExit(f"Retry failed jobs by running again: {failed}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        folder = Path(sys.argv[2])
        run(sys.argv[1], folder, folder.parent.name == "short")
