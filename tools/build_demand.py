"""Reproduce the case demand with the zurich-load-demand generator (case5, unbalanced).

Run from the repository root:  python -m tools.build_demand
Needs a clone of github.com/a239526/zurich-load-demand next to this repository (not versioned
here, ~9 GB). Same settings and seeds as its main.py; writes data/switzerland/5bus/
unbalanced_demand.csv bit for bit, plus the meter allocation (meter IDs, scaling, phases).
Its filter keeps only meters with higher mean demand by day than by night, which also drops
the 77 meters with net injection (rooftop PV behind the meter): none can enter the draw.
Loads one meter at a time (a first pass finds the adequate meters, cached in results/cache/),
then only the drawn meters, instead of the generator's all-in-memory parquet.
"""
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "zurich-load-demand"
OUTPUT = ROOT / "data/switzerland/5bus/unbalanced_demand.csv"
THRESHOLD, INSTALLATION_TYPES = 0.95, ["Single-family house", "Common areas", "Apartment"]  # its main.py

os.chdir(SOURCE)  # the generator uses paths relative to its folder
sys.path.insert(0, str(SOURCE))
import create_demand_csv as generator  # noqa: E402
from create_parquet import filter_metadata, load_smart_meter  # noqa: E402
from data_treatment import filter_daytime_meters, normalize_data  # noqa: E402


def adequate_meters(metadata):
    """Meters kept by the generator's filters, read one at a time."""
    meters = []
    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Meters"):
        meter = int(row["0_meter_id"])
        kept, _ = filter_daytime_meters(normalize_data({meter: load_smart_meter(meter, row["0_installation_type"])}))
        meters += kept
    return meters


def main(output=OUTPUT):
    metadata = filter_metadata(THRESHOLD, INSTALLATION_TYPES)
    cache = ROOT / "results/cache/zurich_adequate_meters.csv"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"meter_id": adequate_meters(metadata)}).to_csv(cache, index=False)
    meters = sorted(pd.read_csv(cache)["meter_id"])  # the generator reads its parquet grouped by meter_id
    # Same draw as create_demand_csv (seed and bus order), to load only the drawn meters.
    rng = np.random.default_rng(generator.SEED_METER)
    config = json.loads((SOURCE / "cases/case5/bus_config.json").read_text(encoding="utf-8"))
    drawn = {m for bus in config.values() for m in rng.choice(meters, size=sum(bus.values()), replace=False)}
    types = metadata.set_index(metadata["0_meter_id"].astype(int))["0_installation_type"]
    data = normalize_data({meter: load_smart_meter(meter, types[meter]) for meter in sorted(drawn)})
    generator.create_demand_csv(data, meters, 5, unbalanced=True, output_path=str(output))


if __name__ == "__main__":
    main()
