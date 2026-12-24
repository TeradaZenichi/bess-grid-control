"""One run: python -m night_20261222.run <job> [short]. Trains, then scores the best and the last actor on the
validation weeks with tools.compare_grid (all grid metrics, cost and time with an empty battery)."""
import json
import sys
from time import perf_counter

import numpy as np
import torch

from . import agents
from .jobs import JOBS, REPLACED
from controllers import mpc
from controllers.sac import policy as sac_policy
from tools import compare_grid


def score(path, case, config, bess, windows):
    act = sac_policy(path, agents.trainer)
    soc = []

    def logged(m):
        soc.append(m["soc"].copy())
        return act(m)
    compare_grid.policy = lambda *_: logged
    rows = compare_grid.evaluate("night", case, config, bess, windows)
    total = {k: float(sum(row[k] for row in rows)) for k in ("cost", "voltage_excess_pu_h", "vuf_excess_pct_h", "overload_frac_h",
                                                          "transfer_loss_kwh", "q_loss_kwh")}
    soc = np.stack(soc)
    return total | dict(empty=float((soc < .11).mean()), soc_mean=float(soc.mean()), soc_low=float(np.quantile(soc, .05)),
                        soc_high=float(np.quantile(soc, .95)), limited=float(np.mean([row["saturation_time_pct"] for row in rows])))


def main(name, short=False):
    started, settings = perf_counter(), JOBS[name]
    if short:
        settings = settings | dict(num_training_episodes=26, warmup_steps=20, learning_starts=40, rollout_steps=16,
                                   night=settings["night"] | dict(every=1))
    trainer = agents.trainer(settings)
    if short:
        trainer.episodes = [w | {"episode_steps": 20} for w in trainer.episodes]
        trainer.validation = [w | {"episode_steps": 8} for w in trainer.validation]
    result = trainer.train(trial=("short_" if short else "") + name)
    folder = trainer.checkpoint.parent
    trained = perf_counter() - started
    torch.save(dict(actor=trainer.actor.state_dict(), settings=vars(trainer.config)), folder / "last.pt")
    curve = [json.loads(line) for line in (folder / "validation.jsonl").read_text().splitlines()]
    config = mpc.Config()
    bess, windows = trainer.bess, compare_grid.windows(trainer.case, config)
    assert compare_grid.WINDOWS == "validation"
    if short:
        windows = [w | {"episode_steps": 8} for w in windows]
    row = dict(job=name, minutes=trained / 60, best_steps=result["evaluation"]["training_steps"],
               curve=[[c["training_steps"], sum(m["raw_cost"] for m in c["monthly"])] for c in curve],
               best=score(folder / "actor.pt", trainer.case, config, bess, windows),
               last=score(folder / "last.pt", trainer.case, config, bess, windows))
    (folder / "row.json").write_text(json.dumps(row, indent=1))
    show = lambda r: "V %.2f U %.2f O %.3f cost %.0f empty %.0f%%" % (
        r["voltage_excess_pu_h"], r["vuf_excess_pct_h"], r["overload_frac_h"], r["cost"], 100 * r["empty"])
    print(f"DONE {name} {trained / 60:.0f} min | best {show(row['best'])} | last {show(row['last'])}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] in REPLACED:
        sys.exit("não treinado: trocado pelo terceiro pacote")
    main(sys.argv[1], len(sys.argv) > 2)
