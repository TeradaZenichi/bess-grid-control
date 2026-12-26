"""Two follow-ups of pv_tune: central optimum with more iterations, and inverters that also give Q at night.
python -m posnatal_20261226.pv_extra <scale>"""
import json
import sys

import torch
from torch import nn

from .pv_curves import Roofs, droop
from .pv_tune import BATCH, STEPS, WEIGHTS, Droop, Free, cost
from .run import OUTPUT


class Night(Droop):
    """Volt-Var by day and night: the output does not switch the Q off."""

    def forward(self, v, available, rating):
        v3, v4, q, v5, v6, v1 = self.points()
        p, day = super().forward(v, available, rating)
        _, always = droop(v3, v4, q, v1=v1, v2=torch.minimum(v1 + .05, v3))(v, available + 1., rating)
        return p, torch.where(available > 0, day, always)


def main(scale):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    roofs, results = Roofs(scale), {}

    def report(name, r):
        r["total"] = sum(WEIGHTS[k] * r[k] for k in WEIGHTS)
        results[name] = r
        (OUTPUT / f"pv_extra_{scale}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        print(name, {k: round(r[k], 3) for k in ("total", "over", "under", "vuf", "overload", "curtailed_pct", "losses", "unsettled")}, flush=True)

    train, slots = torch.as_tensor(roofs.sets["train"]), roofs.available.shape[1]
    for name, count in (("Volt-Var dia e noite (1 curva)", 1), ("Volt-Var dia e noite por inversor", slots)):
        model = Night(count, watt=scale > 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=.08)
        for _ in range(STEPS):
            loss = cost(roofs.metrics(train[torch.randint(len(train), (BATCH,))], model)).mean()
            optimizer.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        report(name, roofs.score(model, stride=2))
    validation = torch.as_tensor(roofs.sets["validation"])
    index = validation[roofs.available[validation][:, roofs.roof].sum(1) > 0][::16]
    free = Free(len(index), slots)
    optimizer = torch.optim.Adam(free.parameters(), lr=.3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 500)
    for _ in range(500):
        loss = cost(roofs.metrics(index, free)).sum()
        optimizer.zero_grad(), loss.backward(), optimizer.step(), schedule.step()
    roofs.sets["sample"] = index.numpy()
    report("Ótimo central (amostra com sol)", roofs.score(free, "sample", batch=10**6))
    tuned = json.loads((OUTPUT / f"pv_{scale}_1.0.json").read_text(encoding="utf-8"))
    for name, file in (("1 curva (amostra)", 11), ("por inversor (amostra)", 12)):
        report(name, roofs.score(torch.load(OUTPUT / f"pv_{scale}_1.0_{file}.pt", weights_only=False), "sample"))


if __name__ == "__main__":
    main(float(sys.argv[1]))
