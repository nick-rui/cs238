"""Export Figure 3 data (SGD momentum, shuffled vs. single-digit block) for pgfplots.

Same filtering and quantiles as plot_momentum.py: variant "gradient", orders
"mixed" and "single_middle", medians and 25th/75th percentiles over 20 episode
seeds x 2 policy seeds. The last row repeats step 200 so a step plot closes.
"""
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
src = ROOT / "results/optimizer_families/SGD_traces.csv"
rows = list(csv.DictReader(src.open() if src.exists() else gzip.open(str(src) + ".gz", "rt")))

out = []
for end in range(5, 201, 5):
    rec = {"t": end - 5}
    for order, tag in (("mixed", "shuf"), ("single_middle", "block")):
        vals = [float(r["momentum"]) for r in rows
                if r["variant"] == "gradient" and r["order"] == order and int(r["step"]) == end]
        assert len(vals) == 40
        q25, q50, q75 = np.quantile(vals, [0.25, 0.5, 0.75])
        rec.update({f"{tag}_lo": q25, f"{tag}_med": q50, f"{tag}_hi": q75})
    out.append(rec)
out.append({**out[-1], "t": 200})

dest = ROOT / "reports/final_report/figures/momentum_block.csv"
with dest.open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(dest, len(out))
