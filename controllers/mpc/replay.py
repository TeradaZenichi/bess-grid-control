"""Economic MPC replay on the idle meter series."""
from ..common.demand import past
from ..common.forecast import forecast
from ..common.settlement import terminal_settlement
from .node_cost import plan


def run(load, prices, weekdays, start, steps, bess, dt, settings, *, current=None, first=None, perfect=False, idle=False):
    """Replay the MPC on one window; return node cost, degradation cost and terminal SoC settlement.

    current: estimate of the load over each step (`current_load`); without it the current step is forecast
    from the past. First is the pre-action reading at the window start.
    """
    day, horizon = round(24 / dt), settings["horizon_hours"] * round(24 / dt) // 24
    if first is None:
        first = current[start] if current is not None else 0.0
    energy, cost, wear = bess["soc_init_frac"] * bess["e_cap_kwh"], 0.0, settings["degradation"]
    for t in range(start, start + steps):
        window = slice(t, min(t + horizon, len(load)))
        if perfect:
            loads = load[window]
        else:
            history = past(load[start:], t - start, settings["history_days"] * day, first)
            loads = forecast(history, weekdays[t:window.stop], settings["forecast"], day=day, days=settings["forecast_days"])
            if current is not None:
                loads[0] = current[t]
        power = 0.0 if idle else plan(loads, prices[window, 0], prices[window, 1], energy, bess, dt,
                                      settings["terminal_price"], wear)[0]
        node = load[t] + power
        cell = (bess["eta_charge"] * power if power > 0 else power / bess["eta_discharge"]) * dt
        energy += cell
        cost += (node * prices[t, 0 if node > 0 else 1] * dt + wear["cycle_cost"] / 2 * abs(cell)
                 + wear["calendar_cost"] * dt * max(energy - wear["calendar_soc"] * bess["e_cap_kwh"], 0.0))
    buy, sell = prices[start + steps - 1]
    return cost + terminal_settlement(bess, energy / bess["e_cap_kwh"], buy, sell)
