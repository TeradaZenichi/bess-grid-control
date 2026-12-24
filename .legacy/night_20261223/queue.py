"""Runs the jobs in order until END and writes every result in the diary: python .legacy/run_night.py [short]."""
import ctypes
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from .jobs import JOBS


END = datetime.now() + timedelta(hours=8)  # nothing runs after this
WORKERS, FREE_GIB = 3, 1.8  # use 1 worker with the computer in use; a run needs about 0.8 GiB
MINUTES = {"mpc": 170, "long": 95, "other": 45}
DIARY = Path(".planning/noite-2026-12-23.md")
LOGS = Path("results/night/logs")


def free_gib():
    status = (ctypes.c_uint64 * 8)()
    status[0] = ctypes.sizeof(status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status[2] / 2**30


def on_low_battery():
    status = (ctypes.c_ubyte * 12)()
    ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status))
    return status[0] == 0 and status[2] < 25


def note(text):
    with DIARY.open("a", encoding="utf-8") as stream:
        stream.write(text + "\n")
    print(text, flush=True)


def record(name, code):
    now = datetime.now().strftime("%H:%M")
    path = Path("results/night") / name / "row.json"
    if code or not path.exists():
        tail = (LOGS / f"{name}.txt").read_text(errors="replace").strip().splitlines()[-1:]
        return note(f"| {name} | FALHOU às {now} | {' '.join(tail)[:120].replace('|', '/')} | | | | | |")
    row = json.loads(path.read_text())
    cells = [f"{r['voltage_excess_pu_h']:.2f} / {r['vuf_excess_pct_h']:.2f} / {r['overload_frac_h']:.3f}" for r in (row["best"], row["last"])]
    note(f"| {name} | {now} | {row['minutes']:.0f} | {row['best_steps']} | {cells[0]} | {cells[1]} | "
         f"{row['best']['cost']:.0f} | {100 * row['best']['empty']:.0f} % |")


def main(short=False):
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)  # no sleep while the queue runs
    LOGS.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {"TQDM_DISABLE": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"}
    waiting = [name for name in JOBS if short or not (Path("results/night") / name).exists()]
    running, warned = {}, False
    while waiting or running:
        for name in [name for name, job in running.items() if job.poll() is not None]:
            code = running.pop(name).returncode
            print(name, "exit", code, flush=True) if short else record(name, code)
        if datetime.now() > END:
            for name, job in running.items():
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(job.pid)], capture_output=True)
                note(f"| {name} | interrompido às {datetime.now():%H:%M} | | | | | | |")
            break
        if on_low_battery() and not warned:
            note(f"\nBateria abaixo de 25 % às {datetime.now():%H:%M}, sem tomada: nenhum treino novo até religar.\n")
            warned = True
        left = END - datetime.now()
        fits = [n for n in waiting if left > timedelta(minutes=MINUTES["mpc" if "_mpc_" in n else "long" if "_long" in n else "other"])]
        if not fits and not running:
            break
        if fits and len(running) < WORKERS and free_gib() > FREE_GIB and not on_low_battery():
            name = fits[0]
            waiting.remove(name)
            log = (LOGS / f"{'short_' if short else ''}{name}.txt").open("w")
            running[name] = subprocess.Popen([sys.executable, "-m", "night_20261223.run", name] + ["short"] * short,
                                             stdout=log, stderr=subprocess.STDOUT, env=environment)
            sleep(8 if short else 40)  # let it load before reading the free memory again
        sleep(2 if short else 10)
    if not short:
        note(f"\nFila encerrada às {datetime.now():%H:%M}. Não iniciados: {', '.join(waiting) or 'nenhum'}.")


if __name__ == "__main__":
    main(len(sys.argv) > 1)
