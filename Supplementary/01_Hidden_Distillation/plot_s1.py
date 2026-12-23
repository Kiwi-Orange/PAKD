"""Rebuild all six MM supplementary panels from Fig_S1 source tables."""

import argparse
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

COLORS = {
    "truth": "#111111",
    "teacher": "#1F78B4",
    "student": "#D62728",
    "qssa": "#4E9F50",
    "fast": "#E64B35",
    "slow": "#3C8DBC",
    "hidden": "#6A51A3",
    "grid": "#D8DDE6",
    "text": "#1F2933",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.0,
            "font.weight": "bold",
            "axes.labelsize": 8.0,
            "axes.labelweight": "bold",
            "axes.titlesize": 8.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 1.05,
            "lines.linewidth": 2.1,
            "figure.dpi": 300,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "mathtext.fontset": "dejavusans",
        }
    )


def style_axis(ax: plt.Axes, grid: bool = True) -> None:
    ax.tick_params(axis="both", which="major", width=0.9, length=3.0, pad=1.5)
    ax.tick_params(axis="both", which="minor", width=0.6, length=1.5)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.15)
    if grid:
        ax.grid(True, which="major", color=COLORS["grid"], lw=0.45, alpha=0.65)


METHOD_LABELS = {
    "analytical": "Truth",
    "qssa": "QSSA",
    "teacher": "Teacher",
    "student": "Student",
}
FIGSIZE = (7.2, 9.4)
ARMS = ("full", "no_hidden")
SEEDS = (42, 43, 44)
ARM_COLORS = [COLORS["student"], COLORS["qssa"]]
ARM_LABELS = ["Full PAKD", "No feature matching"]


def horizontal_grid(ax):
    ax.grid(axis="y", lw=0.53, color="#DBE1E7")
    ax.set_axisbelow(True)


def log_time_ticks(ax: plt.Axes, ticks: list[int] | None = None) -> None:
    if ticks is None:
        ticks = [-8, -5, -2, 1]
    ax.set_xticks(ticks)
    ax.set_xticklabels([rf"$10^{{{t}}}$" for t in ticks])


def style_colorbar(cbar) -> None:
    cbar.outline.set_linewidth(0.7)
    cbar.ax.tick_params(width=0.8, length=2.5, pad=1.5)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")
    for tick in cbar.ax.get_xticklabels():
        tick.set_fontweight("bold")


def landscape(ax, table, surface, levels, label):
    """Use the published cubic interpolation inside the sampled convex hull."""
    table = table.sort_values("test_id")
    x, y = table.E0.to_numpy(), table.S0.to_numpy()
    (rep_idx,) = np.flatnonzero(table.main_figure == 1)
    Xi, Yi = np.meshgrid(surface.columns.to_numpy(), surface.index.to_numpy())
    Zi = surface.to_numpy()
    assert Zi.shape == (100, 100) and len(levels) == 15
    vmin, vmax = levels[0], levels[-1]
    cf = ax.contourf(Xi, Yi, Zi, levels=levels, cmap="RdYlBu_r", vmin=vmin, vmax=vmax, extend="both")

    # Overlay original sampling points
    ax.scatter(x, y, c="black", s=18, edgecolor="white", linewidth=0.5, zorder=3, alpha=0.7)

    # Highlight main-figure condition (no label, to avoid legend clash)
    ax.scatter(
        x[rep_idx],
        y[rep_idx],
        s=95,
        facecolor="none",
        edgecolor=COLORS["student"],
        linewidth=1.6,
        zorder=4,
    )
    # Annotate with arrow instead of legend
    ax.annotate(
        "Main Fig.",
        xy=(x[rep_idx], y[rep_idx]),
        xytext=(x[rep_idx] - 45, y[rep_idx] - 45),
        fontsize=6.4,
        fontweight="bold",
        color=COLORS["text"],
        arrowprops=dict(arrowstyle="-", color=COLORS["text"], lw=0.8),
        ha="right",
        va="top",
        zorder=5,
    )

    lo = min(x.min(), y.min()) * 0.98
    hi = max(x.max(), y.max()) * 1.02
    ax.plot([lo, hi], [lo, hi], color=COLORS["text"], lw=1.0, ls="--", alpha=0.70)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"$E_0$", labelpad=1.5)
    ax.set_ylabel(r"$S_0$", labelpad=1.5)
    ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    style_axis(ax)

    cbar = plt.colorbar(cf, ax=ax, orientation="horizontal", fraction=0.05, pad=0.15)
    cbar.set_label(label, labelpad=8, rotation=0)
    # Clip to 3 ticks for cleanliness
    cbar.locator = mpl.ticker.MaxNLocator(3)
    cbar.update_ticks()
    style_colorbar(cbar)


def phase_errors(fig, spec, table):
    """Rank by full-window QSSA error, retaining the published cutoff pairing."""
    rank = table["rank"].to_numpy()
    np.testing.assert_array_equal(rank, np.arange(1, 51))
    sub = spec.subgridspec(2, 1, hspace=0.12)
    ax_fast = fig.add_subplot(sub[0, 0])
    ax_slow = fig.add_subplot(sub[1, 0])

    styles = {
        "qssa": dict(color=COLORS["qssa"], lw=2.0),
        "teacher": dict(color=COLORS["teacher"], lw=2.1),
        "student": dict(color=COLORS["student"], lw=2.3),
    }

    for method in ["qssa", "teacher", "student"]:
        ax_fast.semilogy(
            rank,
            table[method + "_rmse_at_or_before"],
            ls=":",
            label=METHOD_LABELS[method],
            **styles[method],
        )
        ax_slow.semilogy(
            rank, table[method + "_rmse_after"], ls="-", label=METHOD_LABELS[method], **styles[method]
        )

    ax_fast.set_ylabel("Fast-phase RMSE", labelpad=1.5)
    ax_slow.set_ylabel("Slow-phase RMSE", labelpad=1.5)
    ax_slow.set_xlabel("Rank (easy to hard)", labelpad=1.5)
    ax_fast.tick_params(labelbottom=False)
    ax_fast.set_xlabel("")

    ax_fast.legend(
        frameon=False,
        loc="center left",
        handlelength=1.3,
        ncol=1,
        labelspacing=0.22,
        borderpad=0.0,
        fontsize=6.2,
    )

    for ax in [ax_fast, ax_slow]:
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(5))
        ax.yaxis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=3))
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        style_axis(ax)

    return ax_fast, ax_slow


def transition_distribution(ax, times, histogram):
    valid = times.log10_cutoff_s.to_numpy()
    bins = np.r_[histogram.left_log10_s.to_numpy(), histogram.right_log10_s.iloc[-1]]
    np.testing.assert_array_equal(np.histogram(valid, bins=bins)[0], histogram["count"])
    ax.hist(valid, bins=bins, color=COLORS["slow"], alpha=0.86, edgecolor="white", linewidth=0.8)
    median = float(np.nanmedian(valid))
    q25, q75 = np.nanpercentile(valid, [25, 75])
    xlo = float(np.floor(valid.min() - 0.25))
    xhi = float(np.ceil(valid.max() + 0.25))
    ticks = list(range(int(xlo), int(xhi) + 1))
    ax.axvline(median, color=COLORS["truth"], lw=1.5, ls="--")
    ax.axvspan(q25, q75, color=COLORS["slow"], alpha=0.13, lw=0)
    ax.text(
        0.04,
        0.92,
        rf"median $t^*$ = $10^{{{median:.2f}}}$ s",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.2,
        fontweight="bold",
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.76, pad=0.6),
    )
    ax.set_xlabel(r"$t^*$ (s)", labelpad=1.5)
    ax.set_ylabel("Conditions", labelpad=1.5)
    ax.set_xlim(xlo, xhi)
    log_time_ticks(ax, ticks=ticks)
    ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    style_axis(ax)


def pointset(ax, rows, xpos, spacing, offset=0.049):
    assert tuple(rows.seed) == SEEDS
    for k, (_, r) in enumerate(rows.iterrows()):
        p = np.array([xpos - spacing, xpos + spacing]) + (k - 1) * offset
        ax.plot(p, [r.full, r.no_hidden], color="#8B939B", lw=0.88, zorder=2)
        for j, a in enumerate(ARMS):
            ax.scatter(
                p[j],
                r[a],
                s=27,
                c=ARM_COLORS[j],
                marker="os^"[k],
                edgecolors="k",
                linewidths=0.5,
                zorder=4,
            )
    for j, a in enumerate(ARMS):
        p = xpos + (-spacing if j == 0 else spacing)
        m = rows[a].mean()
        ax.hlines(m, p - offset * 1.86, p + offset * 1.86, color="k", lw=1.7, zorder=3)


def plot(data, out):
    def read(name):
        return pd.read_csv(data / (name + ".csv"), float_precision="round_trip")

    configure_style()
    mpl.rcParams.update(
        {
            "path.simplify": False,
            "font.size": 7.8,
            "axes.labelsize": 7.8,
            "axes.titlesize": 8.4,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.7,
        }
    )
    table = read("a_b_c_test_errors").sort_values("rank")
    contours = read("a_b_contour_grid")
    levels = read("a_b_contour_levels").sort_values("level")
    pairs = read("d_e_paired").sort_values("seed")
    feature = pairs[pairs.panel == "d"]
    table2 = pairs[(pairs.panel == "e") & (pairs.cohort == "Table 2")]
    new_test = pairs[(pairs.panel == "e") & (pairs.cohort == "New")]
    fig = plt.figure(figsize=FIGSIZE)
    layout = fig.add_gridspec(
        3, 2, left=0.08, right=0.98, top=0.92, bottom=0.06, hspace=0.28, wspace=0.18
    )
    for j, (column, label) in enumerate(
        [("a_teacher_log10_rmse", "Teacher RMSE"), ("b_student_rmse_after", "Student RMSE")]
    ):
        surface = contours.pivot(index="S0", columns="E0", values=column)
        landscape(fig.add_subplot(layout[0, j]), table, surface, levels[column].to_numpy(), label)
    phase_errors(fig, layout[1, 0], table)
    ax = fig.add_subplot(layout[1, 1])
    style_axis(ax, grid=False)
    horizontal_grid(ax)
    pointset(ax, feature, 0.5, 0.249, 0.049)
    ax.set_xlim(-0.029, 1.08)
    ax.set_ylim(0, 6.95)
    ax.set_xticks([0.251, 0.749], ARM_LABELS)
    ax.set_ylabel("Relative RMSE (%)", labelpad=1.5)
    handles = [
        Line2D([], [], marker=a, mfc="white", mec="black", mew=0.7, ls="none", ms=4.5, label=str(b))
        for a, b in zip("os^", SEEDS)
    ]
    handles.append(Line2D([], [], color="k", lw=1.65, label="Mean"))
    ax.legend(
        handles=handles,
        frameon=False,
        ncol=4,
        loc="upper center",
        columnspacing=1.0,
        handlelength=1.2,
        handletextpad=0.27,
        borderpad=0.1,
    )
    ax = fig.add_subplot(layout[2, 0])
    style_axis(ax, grid=False)
    horizontal_grid(ax)
    for j, w in enumerate((table2, new_test)):
        pointset(ax, w, 0.5 + j, 0.203, 0.065)
    ax.set_xlim(-0.02, 2.02)
    ax.set_ylim(0, 4.3)
    ax.set_ylabel("RMSE", labelpad=1.5)
    ax.set_xticks([0.5, 1.5], ["Table 2 (24 ICs)", "New test (256 ICs)"])
    ax.legend(
        handles=[
            Patch(facecolor=ARM_COLORS[j], edgecolor="black", lw=0.65, label=label)
            for j, label in enumerate(ARM_LABELS)
        ],
        frameon=False,
        ncol=2,
        loc="upper center",
        columnspacing=1.0,
        handlelength=1.28,
        handletextpad=0.4,
        borderpad=0.2,
        fontsize=6.55,
    )
    transition_distribution(fig.add_subplot(layout[2, 1]), read("f_query_cutoffs"), read("f_histogram"))
    for i, title in enumerate(
        [
            "Teacher error landscape",
            "Student error in slow phase",
            "Phase-decomposed error",
            "Teacher feature recovery",
            "Slow-phase prediction of P",
            "Transition-time distribution",
        ]
    ):
        box = layout[i // 2, i % 2].get_position(fig)
        for shift, txt, size in [(-0.022, "abcdef"[i], 13), (0, title, 9.5)]:
            fig.text(
                box.x0 + shift,
                box.y1 + 0.005,
                txt,
                fontsize=size,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"S1.{ext}", facecolor="white", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    plot(args.data / "Fig_S1", args.out)
