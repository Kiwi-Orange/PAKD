#!/usr/bin/env python3
"""Build Nature-style supplementary Fisher-KPP figures.

The figures extend the main Fisher-KPP figure with 2D trajectory, error,
distillation, and equation-discovery diagnostics. Existing main and 3D
supplementary figures are not modified.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

import make_nature_figure as main


OUT_DIR = ROOT.parent / "_outputs" / ROOT.name / "nature_figure" / "supplementary"
PANEL_DIR = OUT_DIR / "panels"

FIGSIZE = (7.2, 9.4)
EPS = 1e-10

METHODS = ["truth", "teacher", "student"]
METHOD_LABELS = {"truth": "Truth", "teacher": "Teacher", "student": "Student"}
METHOD_COLORS = {
    "truth": main.COLORS["truth"],
    "teacher": main.COLORS["teacher"],
    "student": main.COLORS["student"],
}


def configure_style() -> None:
    main.configure_style()
    mpl.rcParams.update(
        {
            "font.size": 7.7,
            "axes.labelsize": 7.7,
            "axes.titlesize": 8.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.5,
            "figure.constrained_layout.use": False,
        }
    )


def panel_label(ax: plt.Axes, label: str, x: float = -0.08, y: float = 1.12) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color="black",
    )


def style_colorbar(cbar, label_size: float = 6.5) -> None:
    cbar.outline.set_linewidth(0.8)
    cbar.ax.tick_params(width=0.8, length=2.5, pad=1.2, labelsize=label_size)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")


def set_log_time_y(ax: plt.Axes) -> None:
    ax.set_yscale("log")
    ax.set_ylim(main.TIME_POINTS[0], main.TIME_POINTS[-1])
    ax.set_yticks([1e-4, 1e-2, 1e0, 1e1])
    ax.get_yaxis().set_major_formatter(mpl.ticker.LogFormatterMathtext())
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def set_log_time_x(ax: plt.Axes, xmin: float | None = None, xmax: float | None = None) -> None:
    ax.set_xscale("log")
    ax.set_xlim(main.TIME_POINTS[0] if xmin is None else xmin, main.TIME_POINTS[-1] if xmax is None else xmax)
    ax.set_xticks([1e-4, 1e-2, 1e0, 1e1])
    ax.get_xaxis().set_major_formatter(mpl.ticker.LogFormatterMathtext())
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def make_error_cmap() -> mpl.colors.Colormap:
    return mpl.colors.LinearSegmentedColormap.from_list(
        "fisher_error_light",
        ["#fffdf7", "#fee8c8", "#fdbb84", "#f46d43", "#a50026"],
    )


def load_gamma_bundle() -> dict[str, np.ndarray | int | float]:
    data = np.load(main.GAMMA_DATA)
    transition = np.load(main.GAMMA_DATA.with_name(main.GAMMA_DATA.stem + "_transition_matrix.npy"))
    time = np.maximum(data[:, 0], main.TIME_POINTS[0])
    gammas = data[:, -2:]
    raw_phase = np.argmax(gammas, axis=1)
    medians = {phase: np.median(time[raw_phase == phase]) for phase in np.unique(raw_phase)}
    fast_phase = min(medians, key=medians.get)
    slow_phase = max(medians, key=medians.get)
    order = [fast_phase, slow_phase]
    transition = transition[np.ix_(order, order)]
    sorted_idx = np.argsort(time)
    slow = gammas[sorted_idx, slow_phase]
    fast = gammas[sorted_idx, fast_phase]
    switch_idx = np.flatnonzero(np.diff((slow > fast).astype(int)) != 0)
    t_hmm = float(time[sorted_idx[switch_idx[0] + 1]]) if len(switch_idx) else float(np.median(time))
    return {
        "data": data,
        "time": time,
        "gammas": gammas,
        "raw_phase": raw_phase,
        "fast_phase": fast_phase,
        "slow_phase": slow_phase,
        "transition": transition,
        "t_hmm": t_hmm,
    }


def two_regime_values(times: np.ndarray, t_transition: float, fast: float, slow: float) -> np.ndarray:
    return np.where(times < t_transition, fast, slow)


def plot_solution_heatmaps(fig: plt.Figure, spec, trajectories: dict[str, np.ndarray]) -> None:
    sub = spec.subgridspec(1, 4, width_ratios=[1.0, 1.0, 1.0, 0.040], wspace=0.10)
    axes = [fig.add_subplot(sub[0, i]) for i in range(3)]
    cax = fig.add_subplot(sub[0, 3])
    panels = [
        ("truth", "BDF ground truth"),
        ("teacher", "Teacher surrogate"),
        ("student", "PAKD student"),
    ]
    mappable = None
    for i, (key, title) in enumerate(panels):
        ax = axes[i]
        mesh = ax.pcolormesh(
            trajectories["x"],
            main.TIME_POINTS,
            trajectories[key],
            shading="auto",
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
            rasterized=True,
        )
        mappable = mesh
        ax.set_title(title, pad=2.0)
        ax.set_xlim(float(trajectories["x"][0]), float(trajectories["x"][-1]))
        ax.set_xticks([0.0, 0.5, 1.0])
        set_log_time_y(ax)
        main.style_axis(ax, grid=False)
        ax.set_xlabel(r"$x$")
        if i == 0:
            ax.set_ylabel(r"$t$")
        else:
            ax.tick_params(labelleft=False)
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.set_label(r"$u(x,t)$", labelpad=1.0)
    style_colorbar(cbar)


def plot_error_heatmaps(fig: plt.Figure, spec, trajectories: dict[str, np.ndarray]) -> None:
    """Student error heatmap only."""
    sub = spec.subgridspec(1, 2, width_ratios=[1.0, 0.040], wspace=0.10)
    ax = fig.add_subplot(sub[0, 0])
    cax = fig.add_subplot(sub[0, 1])
    student_err = np.abs(trajectories["student"] - trajectories["truth"])
    vmax = max(0.005, float(np.nanpercentile(student_err.ravel(), 99.0)))
    norm = mpl.colors.PowerNorm(gamma=0.55, vmin=0.0, vmax=vmax)
    cmap = make_error_cmap()
    mesh = ax.pcolormesh(
        trajectories["x"],
        main.TIME_POINTS,
        student_err,
        shading="auto",
        cmap=cmap,
        norm=norm,
        rasterized=True,
    )
    ax.set_xlim(float(trajectories["x"][0]), float(trajectories["x"][-1]))
    ax.set_xticks([0.0, 0.5, 1.0])
    set_log_time_y(ax)
    main.style_axis(ax, grid=False)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    cbar = fig.colorbar(mesh, cax=cax)
    cbar.set_label(r"$|e|$", labelpad=1.0)
    cbar.ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
    style_colorbar(cbar)


def key_times(t_hmm: float) -> list[float]:
    candidates = [1e-4, 4e-4, 2e-3, 5e-2, t_hmm, 0.7, 2.5, 10.0]
    clipped = [float(np.clip(t, main.TIME_POINTS[0], main.TIME_POINTS[-1])) for t in candidates]
    selected: list[float] = []
    for value in sorted(clipped):
        if not selected or abs(np.log10(value) - np.log10(selected[-1])) > 0.13:
            selected.append(value)
    fallbacks = [1e-4, 4e-4, 2e-3, 1e-2, 5e-2, 0.25, 0.7, 2.5, 10.0]
    for value in fallbacks:
        if len(selected) >= 8:
            break
        if all(abs(np.log10(value) - np.log10(old)) > 0.13 for old in selected):
            selected.append(value)
    return sorted(selected[:8])


def method_styles() -> dict[str, dict]:
    return {
        "truth": dict(color=METHOD_COLORS["truth"], marker="o", ms=2.7, mfc="white", mec=METHOD_COLORS["truth"], mew=0.75, ls="none"),
        "teacher": dict(color=METHOD_COLORS["teacher"], lw=1.75, ls="--"),
        "student": dict(color=METHOD_COLORS["student"], lw=2.05, ls="-"),
    }


def plot_spatial_profile_atlas(fig: plt.Figure, spec, trajectories: dict[str, np.ndarray], t_hmm: float) -> None:
    """Spatial profile snapshots at 4 key times."""
    sub = spec.subgridspec(1, 4, hspace=0.22, wspace=0.15)
    axes = []
    styles = method_styles()
    marker_idx = np.unique(np.linspace(0, len(trajectories["x"]) - 1, 24, dtype=int))
    targets = [1e-4, t_hmm, 1.0, 10.0]
    for i, target in enumerate(targets):
        ax = fig.add_subplot(sub[0, i])
        axes.append(ax)
        idx = int(np.argmin(np.abs(main.TIME_POINTS - target)))
        for method in METHODS:
            y = trajectories[method][idx]
            if method == "truth":
                ax.plot(
                    trajectories["x"][marker_idx],
                    y[marker_idx],
                    label=METHOD_LABELS[method] if i == 0 else None,
                    **styles[method],
                )
            else:
                ax.plot(trajectories["x"], y, label=METHOD_LABELS[method] if i == 0 else None, **styles[method])
        ax.set_xlim(float(trajectories["x"][0]), float(trajectories["x"][-1]))
        ax.set_ylim(-0.06, 1.06)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.text(
            0.5,
            0.97,
            rf"$t={main.TIME_POINTS[idx]:.2g}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="black",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.4),
        )
        main.style_axis(ax)
        ax.set_xlabel(r"$x$", labelpad=1.0)
        if i == 0:
            ax.set_ylabel(r"$u$", labelpad=1.2)
        else:
            ax.tick_params(labelleft=False)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(
        handles,
        labels,
        loc="center right",
        frameon=False,
        handlelength=1.1,
        columnspacing=0.55,
        labelspacing=0.1,
        borderpad=0.0,
        fontsize=6.2,
    )


def plot_temporal_trace_atlas(fig: plt.Figure, spec, trajectories: dict[str, np.ndarray]) -> None:
    """Temporal traces at 3 key spatial positions."""
    sub = spec.subgridspec(1, 3, hspace=0.22, wspace=0.18)
    axes = []
    styles = method_styles()
    x_targets = [0.10, 0.50, 0.90]
    marker_idx = np.unique(np.linspace(0, len(main.TIME_POINTS) - 1, 17, dtype=int))
    for i, target in enumerate(x_targets):
        ax = fig.add_subplot(sub[0, i])
        axes.append(ax)
        idx = int(np.argmin(np.abs(trajectories["x"] - target)))
        for method in METHODS:
            y = trajectories[method][:, idx]
            if method == "truth":
                ax.semilogx(
                    main.TIME_POINTS[marker_idx],
                    y[marker_idx],
                    label=METHOD_LABELS[method] if i == 0 else None,
                    **styles[method],
                )
            else:
                ax.semilogx(main.TIME_POINTS, y, label=METHOD_LABELS[method] if i == 0 else None, **styles[method])
        set_log_time_x(ax)
        ax.set_ylim(-0.06, 1.06)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.text(
            0.5,
            0.97,
            rf"$x={trajectories['x'][idx]:.2f}$",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=7.2,
            fontweight="bold",
            color="black",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=0.4),
        )
        main.style_axis(ax)
        ax.text(
            0.97,
            0.03,
            r"$t$",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color="black",
        )
        if i == 0:
            ax.set_ylabel(r"$u$", labelpad=1.2)
        else:
            ax.tick_params(labelleft=False)



def front_position(x_grid: np.ndarray, trajectory: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    positions = []
    for values in trajectory:
        shifted = values - threshold
        crossings = np.flatnonzero(np.diff(np.signbit(shifted)))
        if len(crossings):
            j = crossings[0]
            x0, x1 = x_grid[j], x_grid[j + 1]
            y0, y1 = values[j], values[j + 1]
            frac = (threshold - y0) / (y1 - y0 + EPS)
            positions.append(float(x0 + frac * (x1 - x0)))
        else:
            positions.append(float(x_grid[int(np.argmin(np.abs(shifted)))]))
    return np.asarray(positions)


def plot_front_mass(fig: plt.Figure, spec, trajectories: dict[str, np.ndarray]) -> None:
    sub = spec.subgridspec(2, 1, hspace=0.24)
    axes = [fig.add_subplot(sub[0, 0]), fig.add_subplot(sub[1, 0])]
    line_styles = {"truth": "-", "teacher": "--", "student": "-"}
    for method in METHODS:
        front = front_position(trajectories["x"], trajectories[method])
        mass = np.trapz(trajectories[method], trajectories["x"], axis=1)
        axes[0].semilogx(main.TIME_POINTS, front, color=METHOD_COLORS[method], lw=2.0 if method == "student" else 1.75, ls=line_styles[method], label=METHOD_LABELS[method])
        axes[1].semilogx(main.TIME_POINTS, mass, color=METHOD_COLORS[method], lw=2.0 if method == "student" else 1.75, ls=line_styles[method])
    for i, ax in enumerate(axes):
        set_log_time_x(ax)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        main.style_axis(ax)
        if i == 1:
            ax.set_xlabel(r"$t$", labelpad=1.0)
        else:
            ax.tick_params(labelbottom=False)
    axes[0].set_ylabel(r"$x_{u=0.5}$")
    axes[1].set_ylabel(r"$\int u\,dx$")



def build_trajectory_atlas(trajectories: dict[str, np.ndarray], gamma_bundle: dict) -> None:
    fig = plt.figure(figsize=(7.2, 7.0))
    outer = fig.add_gridspec(
        3,
        1,
        height_ratios=[1.0, 1.0, 1.0],
        left=0.08,
        right=0.98,
        bottom=0.06,
        top=0.92,
        hspace=0.28,
    )
    plot_spatial_profile_atlas(fig, outer[0, 0], trajectories, float(gamma_bundle["t_hmm"]))
    plot_temporal_trace_atlas(fig, outer[1, 0], trajectories)
    plot_front_mass(fig, outer[2, 0], trajectories)

    # 统一放置 panel label 和标题
    panel_info = [
        (outer[0, 0], "a", "Spatial profile atlas"),
        (outer[1, 0], "b", "Temporal traces"),
        (outer[2, 0], "c", "Front/mass dynamics"),
    ]
    for cell, label, title in panel_info:
        bbox = cell.get_position(fig)
        y = bbox.y1 + 0.005
        x_label = bbox.x0 - 0.022
        x_title = bbox.x0
        fig.text(x_label, y, label, fontsize=13, fontweight="bold", ha="left", va="bottom")
        fig.text(x_title, y, title, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"fisher_kpp_supp_trajectory_atlas.{ext}", facecolor="white")
    fig.savefig(PANEL_DIR / "fisher_kpp_supp_trajectory_atlas_preview.png", facecolor="white", dpi=300)
    plt.close(fig)


def build_diagnostics(trajectories: dict[str, np.ndarray]) -> None:
    fig = plt.figure(figsize=(7.2, 5.6))
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.0, 0.75],
        left=0.08,
        right=0.98,
        bottom=0.06,
        top=0.92,
        hspace=0.22,
    )
    plot_solution_heatmaps(fig, outer[0, 0], trajectories)
    plot_error_heatmaps(fig, outer[1, 0], trajectories)

    # 统一放置 panel label 和标题（与正文大图一致）
    panel_info = [
        (outer[0, 0], "a", "Full space-time trajectories"),
        (outer[1, 0], "b", "Student error"),
    ]
    for cell, label, title in panel_info:
        bbox = cell.get_position(fig)
        y = bbox.y1 + 0.005
        x_label = bbox.x0 - 0.022
        x_title = bbox.x0
        fig.text(x_label, y, label, fontsize=13, fontweight="bold", ha="left", va="bottom")
        fig.text(x_title, y, title, fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"fisher_kpp_supp_diagnostics.{ext}", facecolor="white")
    fig.savefig(PANEL_DIR / "fisher_kpp_supp_diagnostics_preview.png", facecolor="white", dpi=300)
    plt.close(fig)


def build_figures() -> None:
    warnings.filterwarnings("ignore")
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading checkpoints...", flush=True)
    teacher_bundle = main.load_checkpoint_model(main.TEACHER_MODEL, is_student=False)
    student_bundle = main.load_checkpoint_model(main.STUDENT_MODEL, is_student=True)

    print("Loading HMM posteriors...", flush=True)
    gamma_bundle = load_gamma_bundle()

    print("Solving BDF and evaluating teacher/student...", flush=True)
    trajectories = main.compute_trajectories(teacher_bundle, student_bundle)

    print("Building trajectory atlas...", flush=True)
    build_trajectory_atlas(trajectories, gamma_bundle)

    print("Building diagnostics figure...", flush=True)
    build_diagnostics(trajectories)
    print(f"Saved supplementary figures to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    build_figures()
