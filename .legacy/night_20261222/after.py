"""Third package: each job starts when a run of the queue ends (never more than 3 runs): python -m night_20261222.after."""
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from time import sleep

from .queue import END, LOGS, free_gib, note, on_low_battery, record


waiting = {"ppo_target_VUO_long": "ppo_hold_VUO_lr3_s40", "ppo_target_U": "ppo_hold_VUO_lr3_s39",
           "ppo_target_VUO_g90": "ppo_target_VUO_lr3"}
running = {}
while (waiting or running) and datetime.now() < END:
    for name in [n for n, job in running.items() if job.poll() is not None]:
        record(name, running.pop(name).returncode)
    for before, name in list(waiting.items()):
        if (Path("results/night") / before / "row.json").exists() and free_gib() > 1.8 and not on_low_battery():
            del waiting[before]
            running[name] = subprocess.Popen([sys.executable, "-m", "night_20261222.run", name], stdout=(LOGS / f"{name}.txt").open("w"),
                                             stderr=subprocess.STDOUT, env=os.environ | {"TQDM_DISABLE": "1", "OPENBLAS_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8"})
            sleep(40)
    sleep(5)
for name, job in running.items():
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(job.pid)], capture_output=True)
    note(f"| {name} | interrompido às {datetime.now():%H:%M} | | | | | | |")
note(f"\nTerceiro pacote encerrado às {datetime.now():%H:%M}. Não iniciados: {', '.join(waiting.values()) or 'nenhum'}.")
