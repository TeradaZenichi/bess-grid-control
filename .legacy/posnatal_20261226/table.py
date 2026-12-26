"""Grid score (1000 V + 100 U + 1000 O) and cost of every finished run."""
import json
from pathlib import Path

for path in sorted(Path("results/posnatal_20261226").glob("*/row.json")):
    row = json.loads(path.read_text())
    cells = []
    for kind in ("best", "last"):
        r = row[kind]
        v, u, o = r["voltage_excess_pu_h"], r["vuf_excess_pct_h"], r["overload_frac_h"]
        cells.append(f"{v:.3f}/{u:.2f}/{o:.3f} grid {1000 * v + 100 * u + 1000 * o:.0f} cost {r['cost']:.0f}")
    print(f"{row['job']:26} {row['minutes']:4.0f} | {cells[0]} | {cells[1]}")
