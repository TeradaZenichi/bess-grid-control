"""Residual pilots with the loss margin of the MPC and the edge MPC voltage budget, stopped after HOURS.

First the three cmdp agents, then the same agents without the voltage constraint (does the budget bind?).
Run python pilot_round3.py. A stopped run keeps its best actor and validation.jsonl in results/<case>/unbalance/.
"""
import subprocess
import sys

import pilot_dell


HOURS = 7.75
FREE = dict(variant="residual")
OPTIONS = {"residual_sac": {}, "residual_td3": {}, "residual_ppo": {},
           "residual_sac-free": FREE, "residual_td3-free": FREE, "residual_ppo-free": FREE}
WAVES = (dict(residual_sac=78, residual_td3=78, residual_ppo=156),
         {"residual_sac-free": 78, "residual_td3-free": 78, "residual_ppo-free": 156})


def main(short=False, waves=WAVES):
    pilot_dell.main(waves, short, OPTIONS)


if __name__ == "__main__":
    run = subprocess.Popen([sys.executable, "-c", "import pilot_round3; pilot_round3.main()"])
    try:
        run.wait(HOURS * 3600)
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(run.pid)])  # this run and its workers
        print(f"Stopped after {HOURS} h", flush=True)
