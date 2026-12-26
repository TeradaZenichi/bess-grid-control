"""Does the slower damping settle the curves that did not converge before?"""
import torch
from .pv_curves import Roofs, droop
torch.set_num_threads(3)
r = Roofs(3., 1.)
for name, curve in (("IEEE", droop(1.02, 1.08, .44, 1.06, 1.10)), ("steep", droop(1.0, 1.04, .44, 1.03, 1.07)), ("steeper", droop(1.02, 1.04, .6, 1.02, 1.06))):
    s = r.score(curve, stride=16)
    print(name, {k: round(s[k], 4) for k in ("over", "curtailed_pct", "unsettled", "vmax", "gap", "overload")})
