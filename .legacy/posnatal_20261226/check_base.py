"""The learned base without correction must repeat the economic SAC (the margin of the losses apart)."""
import torch
from controllers import mpc, sac
from controllers.common.policy import policy
from tools import compare_grid
from .run import build
from .variants import LearnedBase

torch.set_num_threads(3)
trainer = build("residual_td3", ["LearnedBase", "Analytic"], dict(seed=41))
trainer.prepare()
last = [*trainer.actor.network.modules()][-1]
torch.nn.init.zeros_(last.weight)
torch.save({"actor": trainer.actor.state_dict(), "settings": vars(trainer.config)}, "results/posnatal_20261226/zero.pt")
windows = [w | {"episode_steps": 192} for w in compare_grid.windows(trainer.case, mpc.Config())]
for name, act in (("SAC", policy(LearnedBase.TEACHER, sac.trainer)),
                  ("base", policy("results/posnatal_20261226/zero.pt", lambda s: build("residual_td3", ["LearnedBase", "Analytic"], s)))):
    compare_grid.policy = lambda *_: act
    rows = compare_grid.evaluate(name, trainer.case, mpc.Config(), trainer.bess, windows)
    print(name, [round(sum(r[k] for r in rows), 4) for k in ("cost", "voltage_excess_pu_h", "vuf_excess_pct_h")])
