"""Compare T4 measurements with the MPC caches on 5bus_v3. Run python -m tests.audit_t4."""
import numpy as np
import torch
from powerflow_torch_environment import MicrogridEnv, TensorAction

from controllers.base import Config, node_scope, shared_case
from controllers.episodes import split_episodes
from controllers.mpc.grid import GridView
from controllers.mpc.replay import LANES, fit_load, load_features, measured_load, node_load
from controllers.sac.observation import calendar_features


def report(name, delta):
    print(f"{name:42} MAE {abs(delta).mean():.8f}  max {abs(delta).max():.8f} kW")


def main():
    torch.set_num_threads(4)
    config = Config.controller("mpc")
    case = shared_case(config.case_path)
    bess = next(b.config for b in case.bess if b.id == config.bess_id)
    v = GridView(case, bess)
    lines = [i for i, e in enumerate(case.network.elements) if "cable_004_" in e.name.lower()]
    train, windows = split_episodes(case)
    starts = [w["start_step"] for w in windows]
    n, steps = len(starts), windows[0]["episode_steps"]
    scope = node_scope(bess["bus"], (s.rsplit(".", 1)[0] for s in case.network.nodes))
    env = MicrogridEnv(case, num_envs=2*n, device="cpu", dtype=torch.float64, controllers={bess["id"]: scope})
    env.select_observation_branches([v.meter])
    obs, _ = env.reset(start_step=starts*2, episode_steps=[steps]*2*n)
    command = env.zero_bess.clone()
    command[n:, v.target] = torch.tensor([[12., 6.], [-5., -4.], [4., 5.]]) / env.base_kva
    before, after, losses, costs = [], [], [], []
    for _ in range(steps):
        meter = -obs.branches.power_kva[:, 0, v.columns, 0].sum(1)
        before.append((meter - obs.previous_bess_pu[:, v.target, :, 0].sum(1) * env.base_kva).numpy())
        command.neg_()
        obs, _, _, _, info = env.step(TensorAction(bess=command))
        meter = -info["branches"].power_kva[:, v.meter, v.columns, 0].sum(1)
        after.append((meter - info["executed_bess"].active_kw[:, v.target].sum(1)).numpy())
        losses.append(info["branches"].power_kva[:, lines, :, 0].sum((1, 2)).numpy())
        costs.append(-info["rewards"]["controllers"][bess["id"]][:n].numpy() / case.dt_h)

    pre, post = np.array(before), np.array(after)
    measured, load = measured_load(case, bess), node_load(case, bess)
    t = np.arange(steps)[:, None] + starts
    reset = t % (-(-len(load) // LANES)) == 0
    print(t.size, "steps per policy,", reset.sum(), "idle cache boundaries")
    report("Pre: idle - measured_load", pre[:, :n] - measured[t])
    report("Pre: idle - measured_load off boundaries", (pre[:, :n] - measured[t])[~reset])
    report("Pre: active - measured_load", pre[:, n:] - measured[t])
    report("Pre: active - idle", pre[:, n:] - pre[:, :n])
    report("Post: active - node_load", post[:, n:] - load[t])
    report("Post: active - idle", post[:, n:] - post[:, :n])
    buy, sell = case.prices[t].transpose(2, 0, 1)
    aggregate = costs / np.where(np.array(costs) > 0, buy, sell)
    report("Post: idle - aggregate - cable losses", post[:, :n] - aggregate - np.array(losses)[:, :n])
    report("Post: idle - cached meter", post[:, :n] - load[t])
    day = round(24 / case.dt_h)
    calendar = calendar_features(case.timestamps, config.observation_timezone)
    x = load_features(load, measured, calendar, day)
    fit = np.concatenate([np.arange(w["start_step"] + day, w["end_step_exclusive"]) for w in train])
    print("Fit rows using validation lags:", np.isin(fit[:, None] - [1, 2, 4, day], t).any(1).sum())
    beta = fit_load(load, measured, calendar, train, day)
    changed = load.copy()
    changed[t] += 1.
    shifted = fit_load(changed, measured, calendar, train, day)
    report("Fit impact of +1 kW in validation", x[fit] @ (shifted - beta))
    local = np.stack([load_features(post[:, n+i], pre[:, n+i], calendar[t[:, i]], day) for i in range(n)], axis=1)
    report("Current estimate: T4 - cache after day 1", (local[day:] - x[t[day:]]) @ beta)


if __name__ == "__main__":
    main()
