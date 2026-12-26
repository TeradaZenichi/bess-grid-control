"""Check changed actions against Torch and compare the saved continuations in closed loop."""
from copy import deepcopy
from types import SimpleNamespace
import json

import torch

from controllers.common.torch_collection import stack_states
from controllers.common.radial import loss_margin
from .check_future import DEST, MODES, OUTPUT, prepare


@torch.enable_grad()
def gradients(t, batch):
    """Compare local improvement directions at identical actions, with a frozen checkpoint critic."""
    action = t.actor.deterministic_action(batch["state"]).detach().requires_grad_()
    def value(x):
        reward, state = t.play(batch, SimpleNamespace(deterministic_action=lambda _: x))
        return reward + t.config.gamma * t.target.v(state)
    grads = {}
    for mode in MODES:
        t.mode = mode
        grads[mode] = torch.autograd.grad(value(action).sum(), action)[0]
    with torch.no_grad():
        direction = torch.nn.functional.normalize(torch.randn_like(action), dim=1)
        h = 1e-3
        fd = (value(action+h*direction)-value(action-h*direction)).flatten() / (2*h)
        stats = {}
        for mode, g in grads.items():
            cosine = torch.nn.functional.cosine_similarity(g, grads["full"])
            valid = (g.norm(dim=1)>1e-7) & (grads["full"].norm(dim=1)>1e-7)
            gap = (fd-(g*direction).sum(1)).abs()
            stats[mode] = dict(cosine_median=float(cosine[valid].median()),
                               opposite=int((cosine[valid]<0).sum()), valid=int(valid.sum()),
                               fd_gap_median=float(gap.median()), fd_gap_p95=float(gap.quantile(.95)))
        return stats


@torch.no_grad()
def check(seed, warm=0):
    t, _, scopes = prepare(seed)
    n = 256
    c = t.collector = t.COLLECTOR(t, n, scopes)
    windows = {i: w | dict(start_step=w["start_step"] + int(torch.randint(w["episode_steps"]-2-warm, (1,))), episode_steps=3+warm)
               for i in range(n) for w in [t.episodes[i % len(t.episodes)]]}
    ids = list(windows)
    def step(action):
        return torch.stack([x[0] for x in c.step(ids, action)])
    states = stack_states(c.reset(windows).values())
    prefix = []
    for _ in range(warm):
        prefix.append(t.explore(states))
        states = step(prefix[-1])
    obs = c.env.observe()
    reward = torch.stack((obs.index, obs.bess_soc[:, c.target]), dim=1)
    old = t.explore(states)
    before = step(old)
    c.reset(windows)
    for action in prefix:
        step(action)
    true = step(t.actor.deterministic_action(states))
    batch = dict(state=states, reward=reward, next_state=before, preview=c.env.observe().ev_setpoint_pu*c.env.base_kva)
    stats = {}
    for mode in ("soc", "full"):
        t.mode = mode
        _, replay = t.play(batch, t.actor)
        _, same = t.play(batch, SimpleNamespace(deterministic_action=lambda _: old))
        gap = (replay - true).abs()[:, -88:-8]
        stats[mode] = dict(same_max=float((same-before).abs().max()),
                           changed_rows=int((gap.amax(1)>1e-5).sum()),
                           value_mae=float((t.target.v(replay)-t.target.v(true)).abs().mean()),
                           groups={key: [float(g.mean()), float(g.max())] for key, g in
                                   zip(("voltage", "angle", "meter", "loading", "vuf", "soc", "previous", "fixed", "forecast"),
                                       gap.split([3,4,6,3,1,1,6,32,24],1))})
    stats["gradient"] = gradients(t, batch)
    print(seed, stats["gradient"], flush=True)
    name = "history" if warm else "check"
    (DEST / f"{name}_{seed}.json").write_text(json.dumps(stats, indent=2))


@torch.no_grad()
def pilots(reserve=False):
    """Compare original best and last policies on the very same validation intervals."""
    t, _, scopes = prepare(41)
    actors = {}
    for seed in (40, 41):
        for file in ("actor", "last"):
            actor = deepcopy(t.actor).eval()
            path = OUTPUT / f"va_EVUO_s{seed}" / f"{file}.pt"
            actor.load_state_dict(torch.load(path, weights_only=False, map_location="cpu")["actor"])
            actors[f"{seed}_{file}"] = actor
    windows = t.validation * len(actors)
    ids = list(range(len(windows)))
    c = t.COLLECTOR(t, len(ids), scopes)
    b, dt = c.battery, c.env.dt
    margin = loss_margin(t.bess, dt)
    print("Margin (kWh)", margin, flush=True)
    states = stack_states(c.reset(dict(enumerate(windows)), full=True).values())
    rows = []
    for _ in range(windows[0]["episode_steps"]):
        soc = c.env.observe().bess_soc[:, c.target]
        actions = torch.cat([actor(x) for actor, x in zip(actors.values(), states.chunk(len(actors)))])
        if reserve:
            energy = (soc - b.min_soc.flatten()[0]) * b.capacity.flatten()[0]
            remaining = energy - margin
            available = energy.minimum(b.discharge_limit.flatten()[0]*dt/b.eta_discharge.flatten()[0])
            floor = -remaining.clamp_min(0) / available.clamp_min(1e-10)
            high = ((b.max_soc.flatten()[0]-soc)*b.capacity.flatten()[0]/dt/b.eta_charge.flatten()[0]).minimum(b.charge_limit.flatten()[0])
            refill = -remaining / (dt*b.eta_charge.flatten()[0]*high.clamp_min(1e-10))
            actions[:, 0] = actions[:, 0].maximum(torch.where(remaining < 0, refill, floor))
        result = c.step(ids, actions)
        if result[0][0] is not None:
            states = torch.stack([x[0] for x in result])
        power = c.env.observe().previous_bess_pu[:, c.target]*c.env.base_kva
        penalty = -sum(c.terms[k]*t.objective()[k] for k in ("voltage", "unbalance", "branch_overload"))*t.case.dt_h
        total = torch.tensor([-r[1] for r in result], dtype=torch.float64)
        rows.append(torch.stack((soc, penalty, power[:, :, 0].sum(1), power[:, :, 1].abs().sum(1), total), dim=-1))
    for i, soc in enumerate(c.env.observe().bess_soc[:, c.target].tolist()):
        rows[-1][i, 4] += t.settlement(soc, *t.case.prices[windows[i]["end_step_exclusive"]-1, :2])
    data = {}
    for name, block in zip(actors, torch.stack(rows).chunk(len(actors), dim=1)):
        soc, penalty, p, q, total = block.unbind(-1)
        low = soc < t.bess["soc_min_frac"] + .01
        data[name] = dict(grid=float(penalty.sum()), cost=float((total-penalty).sum()), low_fraction=float(low.double().mean()),
                          grid_low=float(penalty[low].sum()), monthly=penalty.sum(0).tolist(),
                          mean_abs_p=float(p.abs().mean()), mean_abs_q=float(q.mean()))
        print(name, data[name], flush=True)
    (DEST / ("reserve.json" if reserve else "pilots.json")).write_text(json.dumps(data, indent=2))


@torch.no_grad()
def evaluate(seed):
    t, _, scopes = prepare(seed)
    weights = torch.load(DEST / f"actors_{seed}.pt", weights_only=True)
    actors = []
    for state in weights.values():
        actor = deepcopy(t.actor).eval()
        actor.load_state_dict(state)
        actors.append(actor)
    windows = t.validation * len(actors)
    n = len(windows)
    c = t.COLLECTOR(t, n, scopes)
    states = stack_states(c.reset(dict(enumerate(windows)), full=True).values())
    ids = list(range(n))
    costs = torch.zeros((n, 4), dtype=torch.float64)
    for k in range(windows[0]["episode_steps"]):
        actions = torch.cat([actor(x) for actor, x in zip(actors, states.chunk(len(actors)))])
        rows = c.step(ids, actions)
        if rows[0][0] is not None:
            states = torch.stack([x[0] for x in rows])
        for i, key in enumerate(("voltage", "unbalance", "branch_overload")):
            costs[:, i] -= c.terms[key] * t.objective()[key] * t.case.dt_h
        costs[:, 3] -= torch.tensor([row[1] for row in rows], dtype=torch.float64)
        if k % 96 == 95:
            print(seed, "day", (k+1)//96, flush=True)
    for i, soc in enumerate(c.env.observe().bess_soc[:, c.target].tolist()):
        costs[i, 3] += t.settlement(soc, *t.case.prices[windows[i]["start_step"]+k, :2])
    stats = {}
    for name, row in zip(weights, costs.reshape(len(actors), -1, 4).sum(1)):
        grid = sum(row[:3])
        stats[name] = dict(grid=float(grid), cost=float(row[3]-grid), total=float(row[3]), components=row[:3].tolist())
        print(seed, name, stats[name], flush=True)
    (DEST / f"validation_{seed}.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    pilots()
    pilots(True)
    for seed in (41, 40):
        check(seed)
        check(seed, 7)
        evaluate(seed)
