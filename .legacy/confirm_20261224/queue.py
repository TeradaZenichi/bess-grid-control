"""Runs the JOBS of run.py, four at a time until END; finished ones are skipped, so an interrupted queue just
starts again. usage.csv has the memory and processor use every 5 minutes."""
import ctypes
from datetime import datetime
import json
import os
import subprocess
import sys
from time import sleep, time

from controllers import mpc
from controllers.base import shared_case
from controllers.mpc.replay import meter_series
from night_20261223.queue import free_gib, on_low_battery

from .run import JOBS, OUTPUT


WORKERS, FREE_GIB = 4, 1.8  # a run needs about 0.8 GiB
END = datetime(2026, 12, 25, 10)  # stops what is still running
MINUTES = {True: 100, False: 45}  # residual and other runs, updated by the slowest one finished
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


def cpu_times():
    """Idle and total processor time since the start of Windows."""
    idle, kernel, user = (ctypes.c_uint64() for _ in range(3))
    ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
    return idle.value, kernel.value + user.value


def usage(running):
    """Free memory (GiB), processor use (%), battery (%) and runs."""
    (idle, total), _, (idle_1, total_1) = cpu_times(), sleep(2), cpu_times()
    power = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power))
    with (OUTPUT / "usage.csv").open("a") as file:
        print(f"{datetime.now():%d %H:%M}", f"{free_gib():.1f}", f"{100 - 100 * (idle_1 - idle) / (total_1 - total):.0f}",
              power[2], *running, sep=",", file=file)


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
    waiting = [name for name in JOBS if not any((OUTPUT / p / "row.json").exists() for p in (name, f"{prefix}{name}"))]
    running, failed, logged = {}, [], 0
    while waiting or running:
        for name in [name for name, job in running.items() if job.poll() is not None]:
            code = running.pop(name).returncode
            if not short and not code:
                minutes, kind = json.loads((OUTPUT / name / "row.json").read_text())["minutes"], name.startswith("residual")
                MINUTES[kind] = max(MINUTES[kind], minutes)
            failed += [name] * bool(code)
            say(f"FAILED {name}: see {OUTPUT / f'{prefix}{name}.txt'}" if code else line(name, prefix))
            table(prefix)
        left = (END - datetime.now()).total_seconds() / 60
        if left < 0:
            say(f"time is over, stopped: {', '.join(running) or 'none'}")
            [job.terminate() for job in running.values()]
            break
        if time() - logged > 300:
            usage(running)
            logged = time()
        fits = [name for name in waiting if short or MINUTES[name.startswith("residual")] < left]
        if not fits and not running:
            break
        if fits and len(running) < WORKERS and free_gib() > FREE_GIB and not on_low_battery():
            name = fits[0]
            waiting.remove(name)
            log = (OUTPUT / f"{prefix}{name}.txt").open("w")
            running[name] = subprocess.Popen([sys.executable, "-m", "confirm_20261224.run", name] + ["short"] * short,
                                             stdout=log, stderr=subprocess.STDOUT, env=environment)
            say(f"started {name}")
            sleep(5 if short else 40)  # let it load before reading the free memory again
        sleep(2)
    say(f"end, failed: {', '.join(failed) or 'none'}; not started: {', '.join(waiting) or 'none'}")
