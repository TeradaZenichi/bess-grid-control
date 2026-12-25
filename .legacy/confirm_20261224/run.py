"""One training of the design check with the corrected EV reading: python -m confirm_20261224.run <job> [short].
Trains with the project packages, then scores the best and the last actor on the validation weeks."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
from time import perf_counter

import torch
from powerflow_torch_environment.evse import METER_H  # stops here if the submodule is older than the correction

from controllers import mpc
from controllers.residual_ppo.residual import ResidualPPO
from tools import compare_grid


OUTPUT = Path("results/confirm_20261224")
VUO = ("voltage", "unbalance", "overload")
METRICS = ("voltage_excess_pu_h", "vuf_excess_pct_h", "overload_frac_h", "cost")
JOBS = {  # most important first; package defaults unless stated
    "residual_ppo_s41": ("residual_ppo", dict(seed=41)),
    "residual_ppo_s40": ("residual_ppo", dict(seed=40)),
    "residual_sac_s41": ("residual_sac", dict(seed=41)),
    "residual_td3_s41": ("residual_td3", dict(seed=41)),
    "hold_ppo_VUO_s41": ("hold_ppo", dict(seed=41, objectives=VUO)),
    "hold_ppo_VUO_s40": ("hold_ppo", dict(seed=40, objectives=VUO)),
    "ppo_VUO_s41": ("ppo", dict(seed=41, objectives=VUO, actor_lr=1e-3)),  # learning rate of hold_ppo
    "ppo_VUO_s40": ("ppo", dict(seed=40, objectives=VUO, actor_lr=1e-3)),
    "hold_sac_VUO_s41": ("hold_sac", dict(seed=41, objectives=VUO)),
    "hold_td3_VUO_s41": ("hold_td3", dict(seed=41, objectives=VUO)),
    "hold_ppo_V_s41": ("hold_ppo", dict(seed=41, objectives=("voltage",))),
    "hold_ppo_U_s41": ("hold_ppo", dict(seed=41, objectives=("unbalance",))),
    "hold_ppo_O_s41": ("hold_ppo", dict(seed=41, objectives=("overload",))),
    # Second round: every action of residual_td3 saturated; the penalty of hold_td3 against it
    "residual_td3_pen001_s41": ("residual_td3", dict(seed=41, logit_penalty=.01)),
    "residual_td3_pen001_s40": ("residual_td3", dict(seed=40, logit_penalty=.01)),
    "residual_td3_pen01_s41": ("residual_td3", dict(seed=41, logit_penalty=.1)),
}
# Third round (night of 2026-12-25): is the CMDP needed, does memory help, times of the direct agents, residual with
# other services, second or third seed of each comparison
E, FREE, FIXED, GRU, NOW = ("economic",), dict(variant="residual"), dict(variant="fixed"), dict(architecture="gru"), dict(history_steps=1)
for name, kind, settings, seeds in (
        ("residual_ppo_free", "residual_ppo", FREE, (41, 40)), ("residual_ppo_fixed", "residual_ppo", FIXED, (41, 40)),
        ("residual_ppo_gru", "residual_ppo", GRU, (41, 40)), ("residual_ppo_now", "residual_ppo", NOW, (41, 40)),
        ("hold_ppo_VUO_gru", "hold_ppo", dict(objectives=VUO) | GRU, (41, 40, 39)),
        ("hold_ppo_VUO_now", "hold_ppo", dict(objectives=VUO) | NOW, (41, 40, 39)), ("hold_ppo_VUO", "hold_ppo", dict(objectives=VUO), (39,)),
        ("ppo_E", "ppo", dict(objectives=E), (41,)), ("sac_E", "sac", dict(objectives=E), (41,)),
        ("td3_E", "td3", dict(objectives=E), (41,)), ("td3_VUO", "td3", dict(objectives=VUO), (41,)),
        ("residual_ppo_EVUO", "residual_ppo", dict(objectives=VUO) | FREE, (41, 40)),
        ("residual_ppo_EV", "residual_ppo", dict(objectives=("voltage",)) | FREE, (41,)),
        ("residual_ppo_EO", "residual_ppo", dict(objectives=("overload",)) | FREE, (41,)),
        ("residual_ppo", "residual_ppo", {}, (39,)), ("residual_ppo_fixed", "residual_ppo", FIXED, (39,)),
        ("residual_ppo_free", "residual_ppo", FREE, (39,)), ("residual_ppo_gru", "residual_ppo", GRU, (39,)),
        ("residual_ppo_now", "residual_ppo", NOW, (39,)), ("residual_td3_pen01", "residual_td3", {}, (40,)),
        ("hold_sac_VUO", "hold_sac", dict(objectives=VUO), (40,)), ("hold_td3_VUO", "hold_td3", dict(objectives=VUO), (40,)),
        ("hold_ppo_O_long", "hold_ppo", dict(objectives=("overload",), num_training_episodes=312), (41,)),
        ("residual_sac", "residual_sac", {}, (40,))):
    JOBS |= {f"{name}_s{seed}": (kind, settings | dict(seed=seed)) for seed in seeds}
SHORT = dict(num_training_episodes=26, warmup_steps=20, learning_starts=40, rollout_steps=16, validate_every=200)


class ServicesPPO(ResidualPPO):
    """Residual with fixed weights for the services in config.objectives (V, U, O), plus wear and losses."""

    def objective(self):
        return self.objectives.select(self.config.objectives) | self.objectives.wear()


def score(package, path, trainer, windows):
    """V, U, O and cost of a saved actor, summed over the windows."""
    act = package.policy(path)
    compare_grid.policy = lambda *_: act
    rows = compare_grid.evaluate(path.stem, trainer.case, mpc.Config(), trainer.bess, windows)
    return {key: float(sum(row[key] for row in rows)) for key in METRICS}


def main(name, short=False):
    started, (kind, settings) = perf_counter(), JOBS[name]
    package = compare_grid.LEARNED[kind]
    settings = settings | (SHORT if short else {})
    services = kind == "residual_ppo" and "objectives" in settings
    trainer = ServicesPPO(package.Config(settings)) if services else package.trainer(settings)
    windows = compare_grid.windows(trainer.case, mpc.Config())
    if short:
        trainer.episodes = [w | {"episode_steps": 20} for w in trainer.episodes]
        trainer.validation = windows = [w | {"episode_steps": 8} for w in windows]
    result = trainer.train(trial=f"{'short_' if short else ''}confirm_{datetime.now():%Y%m%d_%H%M%S}")
    minutes, folder = (perf_counter() - started) / 60, trainer.checkpoint.parent
    torch.save({"actor": trainer.actor.state_dict(), "settings": vars(trainer.config)}, folder / "last.pt")
    row = dict(job=name, minutes=minutes, best_steps=result["evaluation"]["training_steps"], run=str(folder),
               best=score(package, trainer.checkpoint, trainer, windows), last=score(package, folder / "last.pt", trainer, windows))
    target = OUTPUT / f"{'short_' if short else ''}{name}"
    shutil.copytree(folder, target, dirs_exist_ok=True)
    (target / "row.json").write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], len(sys.argv) > 2)
