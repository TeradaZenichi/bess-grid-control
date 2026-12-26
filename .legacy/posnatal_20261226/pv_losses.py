"""Volt-Var day and night with inverter losses: LOSS x rating at full Q, quadratic, paid as energy (night from the grid)."""
import torch
from torch import nn
from .pv_curves import Roofs
from .pv_extra import Night
from .pv_tune import BATCH, STEPS, WEIGHTS, cost
from .run import OUTPUT

torch.set_num_threads(2)
roofs = Roofs(1.)
metrics = Roofs.metrics
LOSS = 0.


def with_losses(self, index, curve):
    rows = metrics(self, index, curve)
    _, q = curve(self.sim.pv_voltages(self.solve(index, curve)[0], self.available.shape[1]), self.available[index], self.rating)
    share = (q / self.rating.clamp_min(1e-9))[:, self.roof].square()
    rows["inverter"] = LOSS * (share * self.rating[self.roof]).sum(1) * self.dt
    rows["losses"] = rows["losses"] + rows["inverter"]
    return rows


Roofs.metrics = with_losses
train, slots = torch.as_tensor(roofs.sets["train"]), roofs.available.shape[1]
for LOSS in (.02, .04):
    for name, count in (("1 curva", 1), ("por inversor", slots)):
        torch.manual_seed(0)
        model = Night(count, watt=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=.08)
        for _ in range(STEPS):
            loss = cost(roofs.metrics(train[torch.randint(len(train), (BATCH,))], model)).mean()
            optimizer.zero_grad(), loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 10.)
            optimizer.step()
        r = roofs.score(model, stride=2)
        print(LOSS, name, "total", round(sum(WEIGHTS[k] * r[k] for k in WEIGHTS)), {k: round(r[k], 2) for k in ("over", "under", "vuf", "overload", "losses", "inverter", "kvarh")}, flush=True)
        torch.save(model.state_dict(), OUTPUT / f"pv_night_{LOSS}_{count}.pt")
