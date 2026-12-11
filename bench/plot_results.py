"""Plot bench/results.csv for the README. Run from the repo root:

    python bench/plot_results.py            # all kernels
    python bench/plot_results.py matmul     # only kernels whose name contains "matmul"

Uses the most recent row for each (kernel, label) pair and plots the % of
peak (FLOPs for compute-bound kernels, bandwidth for memory-bound ones).
Saves bench/results.png.
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parent / "results.csv"
OUT = RESULTS.with_suffix(".png")

name_filter = sys.argv[1] if len(sys.argv) > 1 else ""

latest = {}
with RESULTS.open() as f:
    for row in csv.DictReader(f):
        if name_filter in row["kernel"]:
            latest[(row["kernel"], row["label"])] = row  # later rows win

if not latest:
    sys.exit("no matching rows in results.csv")

labels, values, metrics = [], [], []
for (kernel, label), row in latest.items():
    if row["pct_peak_flops"]:
        values.append(float(row["pct_peak_flops"]))
        metrics.append("FLOPs")
    elif row["pct_peak_bw"]:
        values.append(float(row["pct_peak_bw"]))
        metrics.append("bandwidth")
    else:
        continue
    labels.append(f"{kernel}\n{label}" if label else kernel)

fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(labels)), 4))
ax.bar(range(len(values)), values, color="#4a78c2")
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
ax.set_ylabel("% of GPU peak")
ax.set_ylim(0, 100)
ax.set_title(f"% of peak ({'/'.join(sorted(set(metrics)))})")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print(f"saved {OUT}")
