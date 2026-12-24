"""Steps 1 to 3 after the EV reading fix, low priority, one or two at a time; finished files are skipped.
From the repository root: .venv/Scripts/python .legacy/run_refs.py"""
import ctypes
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from night_20261223.queue import free_gib, on_low_battery


OUTPUT = Path("results/refs_20261224")
WORKERS, FREE_GIB = 2, 2.5
VU = "mpc_economic_voltage_unbalance"
FAST = ("idle", "volt_var_watt", "phase_balance", "peak_shaving", "mpc", "balance", "mpc+volt_var_watt", "mpc_perfect")
EDGE = (VU, VU + "_overload", "mpc_economic_unbalance", "mpc_economic_voltage", "mpc_economic_overload")
JOBS = [(name, "validation", part, 2) for name in (*FAST, VU) for part in (0, 1)]
JOBS += [(VU, "train", part, 4) for part in range(4)]
JOBS += [(name, "validation", part, 2) for name in EDGE[1:] for part in (0, 1)]


def start(arguments, log):
    environment = os.environ | {"OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8", "TQDM_DISABLE": "1"}
    return subprocess.Popen([sys.executable, "-u", "-m", *arguments], stdout=log.open("w"), stderr=subprocess.STDOUT,
                            env=environment, creationflags=subprocess.IDLE_PRIORITY_CLASS)


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleep while the queue runs
    OUTPUT.mkdir(parents=True, exist_ok=True)
    say = lambda text: print(f"{datetime.now():%H:%M} {text}", flush=True)
    forecast = OUTPUT / "forecast.txt"
    if not forecast.exists() or "Validation adjusted cost" not in forecast.read_text(encoding="utf-8", errors="replace"):
        say("forecast")
        say(f"forecast exit {start(['controllers.mpc.tools.mpc_forecast'], forecast).wait()}")
    waiting = [job for job in JOBS if not (OUTPUT / f"{job[1]}_{job[0]}_{job[2]}.csv").exists()]
    running = {}
    while waiting or running:
        for job in [job for job, process in running.items() if process.poll() is not None]:
            say(f"{job} exit {running.pop(job).returncode}")
        if waiting and len(running) < WORKERS and free_gib() > FREE_GIB and not on_low_battery():
            job = waiting.pop(0)
            running[job] = start(["refs_20261224.run", *map(str, job)], OUTPUT / f"log_{job[1]}_{job[0]}_{job[2]}.txt")
            sleep(20)  # let it load before reading the free memory again
        sleep(3)
    say("end")
