"""One training of the night of 2026-12-26: python -m posnatal_20261226.run <job> [short]. Jobs are in jobs.json as
{name: [kind, [variants], settings]}. Trains, then scores the best and the last actor on the validation weeks."""
from datetime import datetime
import importlib
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import torch

from controllers import mpc
from controllers.base import shared_case
from controllers.common.policy import policy
from tools import compare_grid
from . import variants


OUTPUT = Path("results/posnatal_20261226")
JOBS = Path(__file__).with_name("jobs.json")
METRICS = ("voltage_excess_pu_h", "vuf_excess_pct_h", "overload_frac_h", "cost")
SHORT = dict(num_training_episodes=26, warmup_steps=20, learning_starts=40, rollout_steps=16, validate_every=200)
CRITICS = {"Decomposed": variants.TwoCritic, "Norm": variants.NormCritic}


def build(kind, names, settings):
    """The package trainer with the variant classes in front of it."""
    package = compare_grid.LEARNED[kind]
    trainer = package.trainer(settings)
    for name in names:
        if name in CRITICS:  # the critic class is looked up in the module of the algorithm
            importlib.import_module(f"controllers.{kind.split('_')[-1]}.train").Critic = CRITICS[name]
    mixins = tuple(getattr(variants, name) for name in names if name != "Norm")
    if mixins:
        cls = type("_".join(names), (*mixins, type(trainer)), {})
        trainer = cls(trainer.config)
    return trainer


def score(path, kind, names, trainer, windows):
    """V, U, O and cost of a saved actor, summed over the windows."""
    act = policy(path, lambda settings: build(kind, names, settings))
    compare_grid.policy = lambda *_: act
    rows = compare_grid.evaluate(path.stem, trainer.case, mpc.Config(), trainer.bess, windows)
    return {key: float(sum(row[key] for row in rows)) for key in METRICS}


def baseline(name, controller):
    """A controller of tools.compare_grid without training."""
    started, config = perf_counter(), mpc.Config()
    case = shared_case(config.case_path)
    bess = next(item.config for item in case.bess if item.id == config.bess_id)
    rows = compare_grid.evaluate(controller, case, config, bess, compare_grid.windows(case, config))
    total = {key: float(sum(row[key] for row in rows)) for key in METRICS}
    (OUTPUT / name).mkdir(exist_ok=True)
    (OUTPUT / name / "row.json").write_text(json.dumps(dict(job=name, minutes=(perf_counter() - started) / 60, best_steps=0,
                                                            run=controller, best=total, last=total), indent=1))


def main(name, short=False):
    started, (kind, names, settings) = perf_counter(), json.loads(JOBS.read_text())[name]
    if kind == "baseline":
        torch.set_num_threads(2)
        return baseline(name, names)
    if "objectives" in settings:
        settings["objectives"] = tuple(settings["objectives"])
    trainer = build(kind, names, settings | (SHORT if short else {}))
    windows = compare_grid.windows(trainer.case, mpc.Config())
    if short:
        trainer.episodes = [w | {"episode_steps": 20} for w in trainer.episodes]
        trainer.validation = windows = [w | {"episode_steps": 8} for w in windows]
    result = trainer.train(trial=f"{'short_' if short else ''}posnatal_{datetime.now():%Y%m%d_%H%M%S}_{name}")
    minutes, folder = (perf_counter() - started) / 60, trainer.checkpoint.parent
    torch.save({"actor": trainer.actor.state_dict(), "settings": vars(trainer.config)}, folder / "last.pt")
    row = dict(job=name, minutes=minutes, best_steps=result["evaluation"]["training_steps"], run=str(folder),
               best=score(trainer.checkpoint, kind, names, trainer, windows), last=score(folder / "last.pt", kind, names, trainer, windows))
    target = OUTPUT / f"{'short_' if short else ''}{name}"
    shutil.copytree(folder, target, dirs_exist_ok=True)
    (target / "row.json").write_text(json.dumps(row, indent=1))
    print(row)


if __name__ == "__main__":
    main(sys.argv[1], len(sys.argv) > 2)
