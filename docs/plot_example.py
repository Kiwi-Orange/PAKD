"""Create the README comparison directly from the MM figure source rows."""

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, required=True)
p.add_argument("--out", type=Path, default=Path("_outputs/mm_comparison.png"))
a = p.parse_args()
df = pd.read_csv(a.data / "Fig_S10/a_e_MM_trajectories.csv")
cut = pd.read_csv(a.data / "Fig_S10/mm_transient_retention_posthoc.csv").iloc[0]
split = df[
    (df.group == "original_hmm") & (df.species == "E") & (~df.in_slow_window)
].time_seconds.max()
end = df[
    (df.group == "original_hmm") & (df.species == "E") & (df.in_slow_window)
].time_seconds.min()
boundary = float(cut["boundary_s"])
if not split < boundary < end:
    raise ValueError("Inconsistent slow-window boundary")
ink = "#173454"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.edgecolor": "#cbd5df",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
    }
)
fig, axs = plt.subplots(1, 4, figsize=(13, 3.55), sharey=True)
fig.subplots_adjust(left=0.058, right=0.981, top=0.73, bottom=0.19, wspace=0.115)
for i, (ax, key, label) in enumerate(
    zip(axs, "ESCP", ["Free enzyme  ·  E", "Substrate  ·  S", "Complex  ·  ES", "Product  ·  P"])
):
    frame = df[df.species == key]
    ax.set_title(label, fontsize=11, weight="bold", color=ink, pad=12)
    ax.axvspan(1e-8, boundary, facecolor="#eff4fc", zorder=0)
    ax.axvline(boundary, c="#88a0c0", lw=1, ls=":")
    ax.grid(axis="y", lw=0.6, color="#dfe6f0")
    for name, colour, style in [("fixed_log", "#147d8b", "--"), ("original_hmm", "#ce4932", "-")]:
        d = frame[frame.group == name]
        ax.plot(
            d.time_seconds, d.student_mean, color=colour, ls=style, lw=2.5, solid_capstyle="round"
        )
    ax.plot(d.time_seconds[::52], d.reference[::52], "o", mec=ink, mfc="white", ms=4, mew=1)
    ax.set(
        xscale="log",
        xlim=(1e-8, 1e2),
        ylim=(-55, 930),
        xticks=[1e-8, 1e-5, 1e-2, 1e1],
        yticks=[0, 200, 400, 600, 800],
    )
    ax.tick_params(axis="both", length=0, pad=5)
    ax.spines[["right", "top"]].set_visible(False)
axs[0].set_ylabel("Concentration", labelpad=8)
handles = [
    Line2D([], [], color=ink, lw=0, marker="o", mfc="white", ms=5, label="Numerical reference"),
    Line2D([], [], c="#ce4932", lw=2.7, label="HMM-weighted student"),
    Line2D([], [], c="#147d8b", lw=2.7, ls="--", label="Log-weighted student"),
]
fig.legend(
    handles=handles,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=11,
    handlelength=2.65,
    columnspacing=3,
    bbox_to_anchor=(0.5, 0.985),
)
fig.supxlabel("Time (s)", fontsize=11, y=0.015)
a.out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=165, facecolor="white")
