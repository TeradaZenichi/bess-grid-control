"""Validation-only audit of energy left for the residual after economic dispatch."""
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from controllers import mpc, residual_ppo
from controllers.base import shared_case
from controllers.episodes import split_episodes
from tools import compare_grid as grid


ROOT = Path("results/pilots/pilot_20261220_230958")
OUT = ROOT / "reserve"
EPS = 1e-8


def run(reserve, residual=False):
    torch.set_num_threads(2)
    config = mpc.Config()
    case = shared_case(config.case_path)
    b = case.bess[0].config
    dt, cap, low = case.dt_h, b["e_cap_kwh"], b["soc_min_frac"]
    windows = split_episodes(case)[1]
    name = ("ppo" if residual else "mpc") + f"_{reserve:g}"
    if residual:
        act = residual_ppo.policy(ROOT / "residual_ppo/actor.pt")
        act.set_limits.__self__.bess["soc_min_frac"] = low + reserve / cap
    elif reserve:
        act = mpc.policy(case, b | {"soc_min_frac": low + reserve / cap})
    else:
        saved = pd.read_csv(ROOT / "analysis/mpc_steps.csv").set_index("index")
        def act(m):
            p = saved.loc[m["index"]]
            np.testing.assert_allclose(m["soc"], p.soc, atol=EPS)
            return np.repeat(np.column_stack((p.p_kw / 3, np.zeros(len(p))))[:, None], 3, axis=1)
    data = []
    step = grid.MicrogridEnv.step
    def policy(m):
        command = act(m)
        policy.base = getattr(act, "base", command[..., 0].sum(1))
        data.append(dict(index=m["index"].copy(), soc=m["soc"].copy(), base=policy.base.copy()))
        return command

    def record(env, action, **kwargs):
        result = step(env, action, **kwargs)
        obs, _, _, failed, info = result
        assert not failed.any()
        terms = info["rewards"]["terms"]["report"]
        data[-1].update({k: -x.numpy().copy() * dt for k, x in terms.items()})
        data[-1].update(end=obs.bess_soc[:, 0].numpy().copy(),
                        loss=info["executed_bess"].inverter_loss_kw[:, 0].numpy().copy() * dt)
        return result

    with patch.object(grid, "policy", lambda *_: policy), patch.object(grid.MicrogridEnv, "step", record):
        rows = pd.DataFrame(grid.evaluate(name, case, config, b, windows))
    d = pd.DataFrame({k: np.concatenate([r[k] for r in data]) for k in data[0]}).sort_values("index")
    p = d.base
    d["available"] = (d.soc - low) * cap + dt * (p.clip(lower=0)*b["eta_charge"] + p.clip(upper=0)/b["eta_discharge"])
    np.testing.assert_allclose(d.available - d.loss, (d.end-low)*cap, atol=EPS)
    assert d.available.min() >= reserve - EPS
    d["blocked"] = (d.available < EPS) & (p.abs() < EPS)
    d["time"] = pd.DatetimeIndex(case.timestamps)[d["index"].astype(int)].tz_convert(config.observation_timezone)
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT / f"{name}_steps.csv", index=False)
    rows.to_csv(OUT / f"{name}_windows.csv", index=False)
    print(name,rows.cost.sum(),d.blocked.sum(),d.voltage.sum(),d.unbalance.sum(),d.loss.sum(),flush=True)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traces = {f.stem[:-6]: pd.read_csv(f) for f in OUT.glob("*_steps.csv")}
    ref = traces["mpc_0"]
    blocked = ref.blocked
    records = []
    for name, d in sorted(traces.items()):
        np.testing.assert_array_equal(d["index"], ref["index"])
        w = pd.read_csv(OUT / f"{name}_windows.csv")
        assert len(d) == 8064 and len(w) == 12
        row = dict(name=name, cost=w.cost.sum(), blocked=d.blocked.sum(), loss_kwh=d.loss.sum(),
                   no_loss_margin=(d.available < EPS).sum(), max_error_kw=w.net_error_max_kw.max())
        for key in ("voltage", "unbalance", "branch_overload"):
            x = d[key]
            row[key] = x.sum()
            row[key+"_steps"] = (x > 0).sum()
            row[key+"_during_original_blocks"] = x[blocked].sum()
            row[key+"_steps_during_original_blocks"] = (x[blocked] > 0).sum()
        records.append(row)
    summary = pd.DataFrame(records).set_index("name")
    summary["extra_chf"] = summary.cost - summary.loc["mpc_0","cost"]
    summary.to_csv(OUT / "summary.csv")
    print(summary.round(5).T.to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.subplots_adjust(left=.07, right=.97, bottom=.18, top=.79, wspace=.28)
    fig.text(.055,.91,"Disponibilidade do BESS e violações em T4 e nos alimentadores",weight="bold",fontsize=16)
    hour = ref.time.str[11:13].astype(int)
    ax = axes[0]
    ax.bar(range(24),100 * blocked.groupby(hour).mean(),color="#12677b")
    ax.set(xlabel="Hora local",ylabel="Intervalos bloqueados (%)",xticks=range(0,24,3),ylim=(0,100))
    ax = axes[1]
    for k,color,title in [("voltage","#b84722","Tensão"),("unbalance","#145e85","VUF")]:
        ax.plot(range(24),100 * ref[k].where(blocked,0).groupby(hour).sum()/ref[k].sum(),
                color=color,marker="o",ms=4,label=title)
    ax.set(xlabel="Hora local",ylabel="Parcela do excesso total (%)",xticks=range(0,24,3))
    ax.legend(frameon=False)
    for ax,title in zip(axes,["Frequência do bloqueio por horário","Excesso acumulado durante o bloqueio"]):
        ax.set_title(title,loc="left",weight="bold")
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
    fig.text(.055,.035,"MPC sem reserva   /   12 semanas de validação de 2023   /   8.064 passos de 15 minutos",color="#526879")
    fig.savefig(OUT / "hours.png",dpi=150)


if __name__ == "__main__":
    for amount in (0, .5, 2):
        run(amount)
    for amount in (0, .5):
        run(amount, residual=True)
    report()
