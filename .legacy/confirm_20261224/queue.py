"""Runs the JOBS of run.py, three at a time; finished ones are skipped, so an interrupted queue just starts again."""
import ctypes
from datetime import datetime
import json
import os
import subprocess
import sys
from time import sleep

from controllers import mpc
from controllers.base import shared_case
from controllers.mpc.replay import meter_series
from night_20261223.queue import free_gib

from .run import JOBS, OUTPUT


WORKERS, FREE_GIB = 3, 1.8  # a run needs about 0.8 GiB
NAMES = "V / U / O / CHF"


def line(name, prefix):
    row = json.loads((OUTPUT / f"{prefix}{name}" / "row.json").read_text())
    cells = ["{:.2f} / {:.2f} / {:.3f} / {:.0f}".format(*row[key].values()) for key in ("best", "last")]
    return f"| {name} | {row['minutes']:.0f} | {row['best_steps']} | {cells[0]} | {cells[1]} |"


def table(prefix):
    """Every finished training so far, in summary.md."""
    done = [name for name in JOBS if (OUTPUT / f"{prefix}{name}" / "row.json").exists()]
    head = [f"| Treino | Min | Passo do melhor | Melhor: {NAMES} | Último: {NAMES} |", "|---|---:|---:|---|---|"]
    (OUTPUT / f"{prefix}summary.md").write_text("\n".join(head + [line(name, prefix) for name in done]) + "\n", encoding="utf-8")


def main(short=False):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleep while the queue runs
    OUTPUT.mkdir(parents=True, exist_ok=True)
    prefix = "short_" if short else ""
    say = lambda text: print(f"{datetime.now():%H:%M} {text}", flush=True)
    config = mpc.Config()
    case = shared_case(config.case_path)
    say("preparing the T4 cache")  # once, before the parallel runs
    meter_series(case, next(item.config for item in case.bess if item.id == config.bess_id))
    environment = os.environ | {"TQDM_DISABLE": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    waiting = [name for name in JOBS if short or not (OUTPUT / name / "row.json").exists()]
    running, failed = {}, []
    while waiting or running:
        for name in [name for name, job in running.items() if job.poll() is not None]:
            code = running.pop(name).returncode
            failed += [name] * bool(code)
            say(f"FAILED {name}: see {OUTPUT / f'{prefix}{name}.txt'}" if code else line(name, prefix))
            table(prefix)
        if waiting and len(running) < WORKERS and free_gib() > FREE_GIB:
            name = waiting.pop(0)
            log = (OUTPUT / f"{prefix}{name}.txt").open("w")
            running[name] = subprocess.Popen([sys.executable, "-m", "confirm_20261224.run", name] + ["short"] * short,
                                             stdout=log, stderr=subprocess.STDOUT, env=environment)
            say(f"started {name}")
            sleep(5 if short else 40)  # let it load before reading the free memory again
        sleep(2)
    say(f"end, failed: {', '.join(failed) or 'none'}")
