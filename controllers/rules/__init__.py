"""Local rule-based BESS controllers from standards and the literature (baselines for grid objectives).

Each rule uses only pre-action measurements at the BESS bus and its transformer meter and returns
per-phase (p, q): p in kW (+ charge), q in kvar (+ injected), as in the environment. The
environment clips commands to the inverter rating and the SoC limits.
"""
import numpy as np


# IEEE 1547-2018, category B default volt-var curve: Q (fraction of the rating, + injected) against V (pu).
VOLT_VAR = ((0.92, 0.98, 1.02, 1.08), (0.44, 0.0, 0.0, -0.44))
# Storage P(V) droop (Zeraati et al. 2016, IEEE TSG): discharge at low voltage, charge at high voltage.
VOLT_WATT = ((0.94, 0.98, 1.02, 1.06), (-1.0, 0.0, 0.0, 1.0))
# Threshold peak shaving (Oudalov et al. 2007): discharge above 80 % of the meter rating, recharge up to 50 %.
PEAK = (0.8, 0.5)
# Phase balancing keeps the SoC near this value with a balanced net power that restores it in about
# SOC_HOURS hours; it covers the inverter losses of the power moved between phases.
SOC_TARGET, SOC_HOURS = 0.5, 1.0


def volt_var_watt(voltage, bess):
    """voltage: (lanes, 3) phase voltages (pu) at the BESS bus; each phase follows its own voltage."""
    s = bess["s_max_kva"] / 3
    q = np.interp(voltage, *VOLT_VAR) * s
    p = np.interp(voltage, *VOLT_WATT) * min(bess["p_charge_max_kw"], bess["p_discharge_max_kw"]) / 3
    room = np.sqrt(s ** 2 - q ** 2)  # reactive power priority, as the volt-var default
    return np.stack((p.clip(-room, room), q), axis=-1)


def hold_power(soc, bess):
    """soc: (lanes,). Balanced net power (kW) that keeps the charge near SOC_TARGET."""
    return ((SOC_TARGET - soc) * bess["e_cap_kwh"] / SOC_HOURS).clip(-bess["p_discharge_max_kw"], bess["p_charge_max_kw"])


def phase_balance(load, soc, bess):
    """load: (lanes, 3, 2) node import per phase without the BESS (kW, kvar); soc: (lanes,).

    Zero-sum per-phase P and Q that make the three meter phases equal, scaled into the phase
    rating (Weckx & Driesen 2015, IEEE TSTE), plus a balanced SoC-holding power.
    """
    hold = hold_power(soc, bess)
    p = load[..., 0].mean(axis=1, keepdims=True) - load[..., 0]  # import after = load + p
    q = load[..., 1] - load[..., 1].mean(axis=1, keepdims=True)  # import after = load - q
    size = np.hypot(p, q).max(axis=1, keepdims=True)
    scale = np.minimum(1, bess["s_max_kva"] / 3 / np.where(size > 0, size, 1))
    return np.stack((p * scale + hold[:, None] / 3, q * scale), axis=-1)


def peak_shaving(load, rating_kva, bess):
    """load: (lanes,) node active import without the BESS (kW); balanced active power only."""
    high, low = (fraction * rating_kva for fraction in PEAK)
    p = np.where(load > high, high - load, (low - load).clip(0)).clip(-bess["p_discharge_max_kw"], bess["p_charge_max_kw"])
    return np.stack((np.repeat(p[:, None] / 3, 3, axis=1), np.zeros((len(p), 3))), axis=-1)
