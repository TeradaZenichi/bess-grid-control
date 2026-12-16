"""Build the 5bus_v2 family of cases: LV feeders with houses spread along them, rooftop PV per house.

Run from the repository root:  python -m tools.build_5bus_v2  (writes 5bus_v3; 5bus_v2 is
build(folder, mv_power_factor=1.0)).
Network: the 5-bus MV feeder and transformers of `switzerland/5bus`, with
- the substation regulated at SOURCE_PU (on-load tap changer) and 50 Hz;
- FEEDERS LV feeders per transformer, each made of cable segments SEGMENTS_M; the houses
  of a node are split evenly over the segment ends (`bus_00X_fFnN`);
- the transformer busbar `bus_00X_lv` keeps the BESS and the fast DC chargers;
- residential EVSEs spread over the feeder nodes, rooftop PV on the houses.
The node demand (aggregated per phase in the demand file) is split over the feeder nodes in
proportion to their houses. Rooftop PV: a share of the houses has PV, sized uniformly in
PV_KWP; systems up to SINGLE_PHASE_KVA are single-phase on a random phase, larger ones
three-phase. The MV PV runs at a fixed power factor (negative: absorbs reactive power).
PV per kWp from ERA5 weather and the ewz tariff come from tools.build_profiles.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/switzerland/5bus"

HOUSES = {"bus_002": 14, "bus_003": 14, "bus_004": 13, "bus_005": 15}  # zurich-load-demand case5 bus_config
CABLE = {"r1": 0.206, "x1": 0.080, "r0": 0.824, "x0": 0.320, "amps": 275.0}  # ohm/km, NAYY 4x150 typical values
FEEDERS = 2
SEGMENTS_M = (150.0, 150.0)
SOURCE_PU = 1.02
FAST_CHARGER_KW = 50.0
PV_KWP = (3.0, 12.0)
SINGLE_PHASE_KVA = 3.6
MV_PV_KWP = 600.0
MV_POWER_FACTOR = -0.95  # absorbs Q, as Swiss DSOs may require (cos phi 0.95); 5bus_v2 ran at 1.0
ADOPTION = 0.9  # high-PV scenario: daytime overvoltage at the BESS node
INVERTER_EFFICIENCY = 0.975  # per conversion, power moved between phases (AC -> DC -> AC); typical 97-98 %
T4_KVA = 125.0  # small rural transformer: occasional overload at the BESS node
SEED = 7


def feeder_nodes(bus):
    return [f"{bus}_f{f}n{n}" for f in range(1, FEEDERS + 1) for n in range(1, len(SEGMENTS_M) + 1)]


def build(folder, segments_m=SEGMENTS_M, adoption=ADOPTION, mv_pv_kwp=MV_PV_KWP, mv_power_factor=MV_POWER_FACTOR, source_pu=SOURCE_PU, seed=SEED,
          t4_kva=T4_KVA, houses_004=HOUSES["bus_004"]):
    """houses_004 scales the bus_004 demand (aggregated profile x houses / 13) and its rooftop PV."""
    folder = Path(folder)
    count = HOUSES | {"bus_004": houses_004}
    (folder / "dss").mkdir(parents=True, exist_ok=True)
    up = Path("../" * len(folder.relative_to(ROOT / "data/switzerland").parts))  # back to data/switzerland
    rng = np.random.default_rng(seed)

    lines = []
    for bus in HOUSES:
        for f in range(1, FEEDERS + 1):
            start = f"{bus}_lv"
            for n, length in enumerate(segments_m, 1):
                km, end = length / 1000, f"{bus}_f{f}n{n}"
                lines.append(f"New Line.cable_{bus[-3:]}_f{f}n{n} phases=3 bus1={start} bus2={end} length=1 units=none "
                             f"R1={CABLE['r1'] * km:.6f} X1={CABLE['x1'] * km:.6f} R0={CABLE['r0'] * km:.6f} "
                             f"X0={CABLE['x0'] * km:.6f} C1=0 C0=0 NormAmps={CABLE['amps']}")
                start = end
    master = (SOURCE / "dss/Master.dss").read_text(encoding="utf-8")
    master = master.replace("Clear\n", "Clear\nSet DefaultBaseFrequency=50\n")  # before the circuit, or OpenDSS keeps 60 Hz
    master = master.replace("pu=1 frequency=60", f"pu={source_pu} frequency=50")
    master = master.replace("bus_004_lv.1.2.3.0] kVAs=[250 250] normhkVA=250", f"bus_004_lv.1.2.3.0] kVAs=[{t4_kva:g} {t4_kva:g}] normhkVA={t4_kva:g}")
    master = master.replace("Set VoltageBases", "! LV feeders\n" + "\n".join(lines) + "\n\nSet VoltageBases")
    (folder / "dss/Master.dss").write_text(master, encoding="utf-8")

    # Houses per feeder node, used for the demand split and the rooftop PV.
    houses = {bus: dict(zip(feeder_nodes(bus), np.array_split(np.arange(n), FEEDERS * len(segments_m))))
              for bus, n in count.items()}
    config = json.loads((SOURCE / "config.json").read_text(encoding="utf-8"))
    config["name"] = f"case5_{folder.name.removeprefix('5bus_')}"
    config["files"] = {"demand": str(up / "5bus/unbalanced_demand.csv"), "prices": str(up / "prices/ewz_2023_2024.csv"),
                       "devices": "devices.json", "pv": "pv.csv", "ev_sessions": str(up / "../EV/ev_sessions.csv")}
    config["network"]["master"] = "dss/Master.dss"
    config["network"]["load_bus_map"] = {bus: {node: len(ids) / HOUSES[bus] for node, ids in nodes.items()}  # sums to count / HOUSES
                                         for bus, nodes in houses.items()}
    config["grid"]["v_ref_pu"] = source_pu
    (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    devices = json.loads((SOURCE / "devices.json").read_text(encoding="utf-8"))
    devices["bess"] = [item | {"inverter_efficiency": INVERTER_EFFICIENCY} for item in devices["bess"]]
    by_bus = {}
    for evse in devices["evse"]:
        bus = evse["bus"].removesuffix("_lv")
        if evse["p_max_kw"] < FAST_CHARGER_KW:  # residential chargers along the feeders, fast chargers on the busbar
            nodes = feeder_nodes(bus)
            evse["bus"] = nodes[by_bus.get(bus, 0) % len(nodes)]
            by_bus[bus] = by_bus.get(bus, 0) + 1
    shape = pd.read_csv(ROOT / "data/switzerland/pv/pv_era5_zurich_1kwp.csv")  # python -m tools.build_profiles
    unit = shape["pv_kw_per_kwp"]
    profiles = pd.DataFrame({"timestamp": shape["timestamp"], "pv1_kw": (unit * mv_pv_kwp).round(4)})
    pv = devices["pv"][0] | {"p_max_kw": mv_pv_kwp, "s_max_kva": round(mv_pv_kwp / abs(mv_power_factor), 1),  # P at full Q
                              "power_factor": mv_power_factor, "profile": "pv.csv:pv1_kw"}
    devices["pv"], rooftop = [pv], {}
    for bus, nodes in houses.items():
        for node, ids in nodes.items():
            phases = np.zeros(3)
            for size in rng.uniform(*PV_KWP, size=rng.binomial(len(ids), adoption)):
                if size <= SINGLE_PHASE_KVA:
                    phases[rng.integers(3)] += size
                else:
                    phases += size / 3
            rooftop[node] = phases.round(2).tolist()
            if not phases.any():
                continue
            name = f"roof_{node.removeprefix('bus_')}"
            for phase, kwp in zip("abc", phases):
                profiles[f"{name}_{phase}_kw"] = (unit * kwp).round(4)
            profiles[f"{name}_kw"] = profiles[[f"{name}_{phase}_kw" for phase in "abc"]].sum(axis=1)
            devices["pv"].append({**pv, "id": name, "bus": node, "dispatch_mode": "per_phase",
                                  "p_max_kw": round(phases.sum(), 3), "s_max_kva": round(phases.sum(), 3), "power_factor": 1.0,
                                  "profile": f"pv.csv:{name}_kw",
                                  "phase_profiles": {phase: f"pv.csv:{name}_{phase}_kw" for phase in "abc"}})
    devices["scenario_note"] = (f"{folder.name}: {FEEDERS} LV feeders per node of {'+'.join(f'{x:.0f}' for x in segments_m)} m, "
                                f"houses spread over the segment ends, substation at {source_pu} pu, 50 Hz; rooftop PV on "
                                f"{adoption:.0%} of the houses ({PV_KWP[0]}-{PV_KWP[1]} kWp, single-phase up to {SINGLE_PHASE_KVA} kVA); "
                                f"MV PV {mv_pv_kwp:.0f} kWp at bus_005, power factor {mv_power_factor:g}; BESS and fast chargers on the transformer busbars; "
                                f"T4 {t4_kva:g} kVA, {houses_004} houses at bus_004 (demand scaled from 13).")
    (folder / "devices.json").write_text(json.dumps(devices, indent=2), encoding="utf-8")
    profiles.to_csv(folder / "pv.csv", index=False)
    return rooftop


if __name__ == "__main__":
    print(build(ROOT / "data/switzerland/5bus_v3"))
