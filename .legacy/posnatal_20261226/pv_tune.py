"""Tunes roof inverter curves through the simulator: python -m posnatal_20261226.pv_tune <scale> <kva per kWp>.
Trains on 2023 daylight steps outside the validation weeks, compares on the validation weeks; pv_<scale>_<kva>.json."""
import json
import sys
from time import perf_counter

import torch
from torch import nn

from .pv_curves import REFERENCES, Roofs, droop
from .run import OUTPUT

WEIGHTS = {"over": 1000., "under": 1000., "vuf": 100., "overload": 1000., "curtailed": .12, "losses": .12, "mismatch": 5.}  # CHF per unit
STEPS, BATCH = 150, 192


class Droop(nn.Module):
    """Volt-Var and Volt-Watt breakpoints, shared (count 1) or one curve per roof phase."""

    def __init__(self, count, watt=True):
        super().__init__()
        self.watt = watt
        self.raw = nn.Parameter(torch.zeros(6, count, dtype=torch.float64))

    def points(self):
        s = self.raw.sigmoid()  # starts at the middle of each range
        v3, v4, q = .98 + .06 * s[0], .02 + .06 * s[1], .6 * s[2]
        v5, v6 = 1.0 + .08 * s[3], .04 + .05 * s[4]
        return v3, v3 + v4, q, v5, v5 + v6, .97 - .05 * s[5]

    def forward(self, v, available, rating):
        v3, v4, q, v5, v6, v1 = self.points()
        return droop(v3, v4, q, *((v5, v6) if self.watt else ()), v1=v1, v2=torch.minimum(v1 + .05, v3))(v, available, rating)


class Neural(nn.Module):
    """One small network for every inverter, with its own voltage and output only."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 2)).double()
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 0.)

    def forward(self, v, available, rating):
        x = self.net(torch.stack(((v - 1.02) / .03, available / rating.clamp_min(1e-9)), dim=-1))
        q = torch.where(available > 0, .6 * rating * x[..., 0].tanh(), 0.)
        p = available * (x[..., 1] + 3).sigmoid()
        return torch.minimum(p, (rating.square() - q.square()).clamp_min(1e-12).sqrt()), q


class Free(nn.Module):
    """Independent P and Q of every roof phase and step: central optimum with full information."""

    def __init__(self, steps, slots):
        super().__init__()
        self.q, self.p = (nn.Parameter(torch.full((steps, slots), value, dtype=torch.float64)) for value in (0., 4.))

    def forward(self, v, available, rating):
        q = torch.where(available > 0, .6 * rating * self.q.tanh(), 0.)
        p = available * (self.p.sigmoid() / torch.sigmoid(torch.tensor(4.)))
        return torch.minimum(torch.minimum(p, available), (rating.square() - q.square()).clamp_min(1e-12).sqrt()), q


def cost(rows):
    return sum(weight * rows[name] for name, weight in WEIGHTS.items())


def main(scale=1., kva=1.):
    torch.set_num_threads(2)
    torch.manual_seed(0)
    roofs = Roofs(scale, kva)
    target = OUTPUT / f"pv_{scale}_{kva}.json"
    results = {}

    def report(name, r, started, **extra):
        r["total"] = sum(WEIGHTS[k] * r[k] for k in WEIGHTS)
        results[name] = r | extra
        target.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{name:42s} total {r['total']:8.0f} over {r['over']:6.2f} hours {r['hours']:4.0f} vmax {r['vmax']:.3f} under {r['under']:.2f} "
              f"curt {r['curtailed_pct']:5.2f} % vuf {r['vuf']:6.1f} overload {r['overload']:5.2f} losses {r['losses']:6.0f} kvarh {r['kvarh']:6.0f} "
              f"unsettled {r['unsettled']:.0f} {perf_counter() - started:.0f} s", flush=True)

    for name, curve in REFERENCES.items():
        report(name, roofs.score(curve, stride=2), perf_counter())
    train = torch.as_tensor(roofs.sets["train"])
    light = train[roofs.available[train][:, roofs.roof].sum(1) > .2 * roofs.rating[roofs.roof].sum()]
    slots = roofs.available.shape[1]
    for name, model, rate in (("Volt-Var calibrada (1 curva)", Droop(1, False), .08), ("Volt-Var + Volt-Watt calibradas (1 curva)", Droop(1), .08),
                              ("Volt-Var + Volt-Watt por inversor", Droop(slots), .08), ("Rede neural local", Neural(), 3e-3)):
        started, optimizer = perf_counter(), torch.optim.Adam(model.parameters(), lr=rate)
        for step in range(STEPS):
            index = torch.cat((light[torch.randint(len(light), (BATCH * 3 // 4,))], train[torch.randint(len(train), (BATCH // 4,))]))
            loss = cost(roofs.metrics(index, model)).mean()
            optimizer.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        points = [p.tolist() for p in model.points()] if isinstance(model, Droop) else None
        report(name, roofs.score(model, stride=2), started, points=points)
        torch.save(model, OUTPUT / f"pv_{scale}_{kva}_{len(results)}.pt")

    # Central optimum on every 16th validation step with sun, next to the same steps of the other curves
    validation = torch.as_tensor(roofs.sets["validation"])
    index = validation[roofs.available[validation][:, roofs.roof].sum(1) > 0][::16]
    started, free = perf_counter(), Free(len(index), slots)
    optimizer = torch.optim.Adam(free.parameters(), lr=.1)
    for _ in range(120):
        loss = cost(roofs.metrics(index, free)).sum()
        optimizer.zero_grad(), loss.backward(), optimizer.step()
    roofs.sets["sample"] = index.numpy()
    report("Ótimo central (amostra com sol)", roofs.score(free, "sample", batch=10**6), started)
    for name, curve in (("fp 1 (amostra com sol)", REFERENCES["fp 1 (caso)"]), ("Volt-Var IEEE (amostra com sol)", REFERENCES["Volt-Var IEEE 1547 B"]),
                        ("Rede neural local (amostra com sol)", model)):
        report(name, roofs.score(curve, "sample"), perf_counter())


if __name__ == "__main__":
    main(*map(float, sys.argv[1:]))
