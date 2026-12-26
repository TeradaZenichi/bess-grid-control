"""Runs jobs.json, WORKERS at a time until END; finished ones are skipped, so an interrupted queue just starts again:
PYTHONPATH=.legacy python -m posnatal_20261226.queue. usage.csv has free memory and battery every 5 minutes."""
import ctypes
from datetime import datetime
import json
import os
import subprocess
import sys
from time import sleep, time

from .run import JOBS, OUTPUT


WORKERS, FREE_GIB = 3, 1.8
END = datetime(2026, 12, 26, 8, 40)  # stops what is still running
MINUTES = {"direct": 50, "hold": 50, "residual": 130}  # updated by the slowest one finished


class Memory(ctypes.Structure):
    _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong), *((n, ctypes.c_ulonglong) for n in
                ("total", "free", "total_page", "free_page", "total_virtual", "free_virtual", "extended"))]


def free_gib():
    memory = Memory(length=ctypes.sizeof(Memory))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory))
    return memory.free / 2**30


def power():
    """(plugged in, battery %)"""
    state = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(state))
    return state[0] == 1, state[2]


def family(job):
    return job[0].split("_")[0] if "_" in job[0] else "direct"


def line(name):
    row = json.loads((OUTPUT / name / "row.json").read_text())
    cells = ["{:.2f} / {:.2f} / {:.3f} / {:.0f}".format(*row[key].values()) for key in ("best", "last")]
    return f"| {name} | {row['minutes']:.0f} | {row['best_steps']} | {cells[0]} | {cells[1]} |"


def table():
    names = sorted(path.parent.name for path in OUTPUT.glob("*/row.json") if not path.parent.name.startswith("short_"))
    head = ["| Treino | Min | Passo do melhor | Melhor: V / U / O / CHF | Último: V / U / O / CHF |", "|---|---:|---:|---|---|"]
    (OUTPUT / "summary.md").write_text("\n".join(head + [line(name) for name in names]) + "\n", encoding="utf-8")


def main():
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleep while the queue runs
    say = lambda text: print(f"{datetime.now():%H:%M} {text}", flush=True)
    environment = os.environ | {"TQDM_DISABLE": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    running, tried, logged = {}, set(sys.argv[1:]), 0
    orphans = set(sys.argv[1:])  # still running from an interrupted queue
    kinds = {}
    while True:
        jobs = json.loads(JOBS.read_text())
        for name in [name for name, job in running.items() if job.poll() is not None]:
            code = running.pop(name).returncode
            if code:
                say(f"FAILED {name}")
            else:
                minutes = json.loads((OUTPUT / name / "row.json").read_text())["minutes"]
                MINUTES[kinds[name]] = max(minutes, MINUTES[kinds[name]])
                say(line(name))
                table()
        orphans = {name for name in orphans if not (OUTPUT / name / "row.json").exists()}
        left = (END - datetime.now()).total_seconds() / 60
        if left < 0:
            say(f"time is over, stopped: {', '.join(running) or 'none'}")
            [job.terminate() for job in running.values()]
            break
        plugged, battery = power()
        if time() - logged > 300:
            with (OUTPUT / "usage.csv").open("a") as file:
                print(f"{datetime.now():%d %H:%M}", f"{free_gib():.1f}", battery, *running, sep=",", file=file)
            logged = time()
        waiting = [name for name in jobs if name not in tried and not (OUTPUT / name / "row.json").exists()
                   and MINUTES[family(jobs[name])] < left]
        if waiting and len(running) + len(orphans) < WORKERS and free_gib() > FREE_GIB and (plugged or battery > 50):
            name = waiting[0]
            tried.add(name)
            kinds[name] = family(jobs[name])
            running[name] = subprocess.Popen([sys.executable, "-m", "posnatal_20261226.run", name], env=environment,
                                             stdout=(OUTPUT / f"{name}.txt").open("w"), stderr=subprocess.STDOUT)
            say(f"started {name}")
            sleep(40)  # let it load before reading the free memory again
        sleep(5)


if __name__ == "__main__":
    main()
