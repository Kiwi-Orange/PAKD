#!/usr/bin/env python3
"""Build Nature-style supplementary figures for the HPN-DREAM cancer example."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FixedLocator, LogLocator, MaxNLocator

import make_nature_figure as base


OUT_DIR = ROOT.parent / "_outputs" / ROOT.name / "nature_figure" / "supplementary"
PANEL_DIR = OUT_DIR / "panels"

FIGSIZE = (7.2, 9.4)
EPS = 1e-8

KEY_PROTEINS = [
    "EGFR_pY1068",
    "AKT_pS473",
    "AKT_pT308",
    "MAPK_pT202_Y204",
    "MEK1_pS217_S221",
    "mTOR_pS2448",
    "S6_pS235_S236",
    "S6_pS240_S244",
    "p70S6K_pT389",
    "4EBP1_pS65",
    "STAT3_pY705",
    "YB-1_PS102",
]

TRAJECTORY_PANELS = [
    ("EGFR_pY1068", "EGF|None"),
    ("EGFR_pY1173", "NRG1|None"),
    ("AKT_pS473", "IGF1|None"),
    ("AKT_pT308", "Insulin|None"),
    ("MAPK_pT202_Y204", "HGF|None"),
    ("MEK1_pS217_S221", "EGF|GSK690693"),
    ("mTOR_pS2448", "Serum|None"),
    ("S6_pS235_S236", "FGF1|None"),
    ("S6_pS240_S244", "FGF1|GSK690693_GSK1120212"),
    ("p70S6K_pT389", "Serum|PD173074"),
    ("STAT3_pY705", "HGF|PD173074"),
    ("YB-1_PS102", "Serum|PD173074"),
]

LIGAND_TRAJECTORY_CONDITIONS = [
    "Serum|None",
    "NRG1|None",
    "Insulin|None",
    "IGF1|None",
    "HGF|None",
    "FGF1|None",
    "EGF|None",
]

PERTURBATION_TRAJECTORY_CONDITIONS = [
    "Serum|PD173074",
    "NRG1|PD173074",
    "HGF|PD173074",
    "FGF1|GSK690693_GSK1120212",
    "EGF|GSK690693",
    "Insulin|GSK690693_GSK1120212",
    "IGF1|GSK690693",
]

CORE_TRAJECTORY_PROTEINS = [
    "EGFR_pY1068",
    "AKT_pS473",
    "AKT_pT308",
    "MAPK_pT202_Y204",
    "mTOR_pS2448",
    "S6_pS235_S236",
]

DOWNSTREAM_TRAJECTORY_PROTEINS = [
    "MEK1_pS217_S221",
    "S6_pS240_S244",
    "p70S6K_pT389",
    "4EBP1_pS65",
    "STAT3_pY705",
    "YB-1_PS102",
]

REP_CONDITIONS = [
    "None|None",
    "EGF|None",
    "NRG1|None",
    "HGF|None",
    "FGF1|GSK690693_GSK1120212",
    "Serum|PD173074",
]

EDGE_CLASS_COLORS = {
    "Common": "#303030",
    "Teacher-only": "#0B67A3",
    "Student-only": "#C81E1E",
}


def configure_style() -> None:
    base.configure_style()
    mpl.rcParams.update(
        {
            "font.size": 6.9,
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.4,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "legend.fontsize": 5.9,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.035,
        }
    )


def panel_label(ax: plt.Axes, letter: str, x: float = -0.12, y: float = 1.12) -> None:
    ax.text(
        x,
        y,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=13,
        fontweight="bold",
        color="black",
    )


def add_group_label(fig: plt.Figure, axes: list[plt.Axes], letter: str, xpad: float = 0.030, ypad: float = 0.006) -> None:
    boxes = [ax.get_position() for ax in axes]
    fig.text(
        min(box.x0 for box in boxes) - xpad,
        max(box.y1 for box in boxes) + ypad,
        letter,
        fontsize=15,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def condition_to_underscore(condition: str) -> str:
    return condition.replace("|", "_")


def condition_to_pipe(condition: str) -> str:
    if "|" in condition:
        return condition
    parts = condition.split("_", 1)
    return f"{parts[0]}|{parts[1]}" if len(parts) == 2 else condition


def condition_short(condition: str) -> str:
    return base.condition_label(condition).replace(" + ", "\n+ ")


def style_cbar(cbar, label_size: float = 5.8) -> None:
    cbar.outline.set_linewidth(0.75)
    cbar.ax.tick_params(width=0.8, length=2.2, pad=1.0, labelsize=label_size)
    for tick in cbar.ax.get_yticklabels():
        tick.set_fontweight("bold")


def load_predictions() -> tuple[dict, np.ndarray, np.ndarray, tuple, tuple]:
    high = base.load_high_res()
    teacher_bundle = base.load_model(base.TEACHER_MODEL)
    student_bundle = base.load_model(base.STUDENT_MODEL)
    teacher_predictions = base.predict_model(teacher_bundle[0], teacher_bundle[1], high["x"])
    student_predictions = base.predict_model(student_bundle[0], student_bundle[1], high["x"])
    return high, teacher_predictions, student_predictions, teacher_bundle, student_bundle


def load_experimental() -> tuple[np.ndarray, np.ndarray, dict]:
    exp_path = base.resolve_experimental_path()
    _, x_exp, y_exp, info_exp = base.load_midas(exp_path)
    return x_exp, y_exp, info_exp


def all_condition_series(x_exp: np.ndarray, y_exp: np.ndarray, info_exp: dict) -> dict[str, dict]:
    series: dict[str, dict] = {}
    needed_conditions = (
        REP_CONDITIONS
        + [cond for _, cond in TRAJECTORY_PANELS]
        + LIGAND_TRAJECTORY_CONDITIONS
        + PERTURBATION_TRAJECTORY_CONDITIONS
    )
    for condition in sorted(set(needed_conditions)):
        stimulus, inhibitor = condition.split("|")
        try:
            series[condition] = base.aggregate_condition_series(
                x_exp,
                y_exp,
                info_exp,
                stimulus,
                inhibitor,
                max_time=240.0,
            )
        except Exception:
            continue
    return series


def dense_condition_trajectory(high: dict, predictions: np.ndarray, condition: str) -> tuple[np.ndarray, np.ndarray]:
    return base.condition_trajectory(high, predictions, condition)


def interpolate_dense(times_dense: np.ndarray, values_dense: np.ndarray, times: np.ndarray) -> np.ndarray:
    out = np.empty((len(times), values_dense.shape[1]), dtype=float)
    for j in range(values_dense.shape[1]):
        out[:, j] = np.interp(times, times_dense, values_dense[:, j])
    return out


def robust_range(values: np.ndarray, axis=0, floor: float = 0.05) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    spread = np.nanpercentile(values, 95, axis=axis) - np.nanpercentile(values, 5, axis=axis)
    std = np.nanstd(values, axis=axis)
    median_abs = np.nanmedian(np.abs(values), axis=axis)
    floor_val = np.maximum(floor, 0.10 * median_abs)
    return np.where(spread > floor_val, spread, np.maximum(std, floor_val))


def scaled_rmse(pred: np.ndarray, ref: np.ndarray, scale: np.ndarray | float) -> np.ndarray:
    rmse = np.sqrt(np.nanmean((pred - ref) ** 2, axis=0))
    return rmse / (np.asarray(scale, dtype=float) + EPS)


def normalized_rmse(pred: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return scaled_rmse(pred, ref, robust_range(ref, axis=0))


def display_nrmse(values: np.ndarray) -> np.ndarray:
    return np.log10(1.0 + np.asarray(values, dtype=float))


def compute_fit_tables(
    high: dict,
    teacher_predictions: np.ndarray,
    student_predictions: np.ndarray,
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    info_exp: dict,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teacher_rows = []
    student_rows = []
    distribution_rows = []
    teacher_proteins = high["protein_names"]
    exp_proteins = info_exp["protein_names"]
    exp_scale = {}
    teacher_scale = {}
    for protein in KEY_PROTEINS:
        if protein in exp_proteins:
            exp_idx = exp_proteins.index(protein)
            exp_scale[protein] = float(robust_range(y_exp[:, exp_idx], axis=None))
        if protein in teacher_proteins:
            high_idx = teacher_proteins.index(protein)
            teacher_scale[protein] = float(robust_range(teacher_predictions[:, high_idx], axis=None))
    for condition in high["condition_names"]:
        stim, inhib = condition.split("|")
        try:
            exp_series = base.aggregate_condition_series(x_exp, y_exp, info_exp, stim, inhib, max_time=240.0)
        except Exception:
            continue
        t_teacher, teacher_traj = dense_condition_trajectory(high, teacher_predictions, condition)
        _, student_traj = dense_condition_trajectory(high, student_predictions, condition)
        teacher_at_exp = interpolate_dense(t_teacher, teacher_traj, exp_series["time"])
        exp_vals = exp_series["median"]
        exp_rmse_values = []
        fid_rmse_values = []
        for protein in KEY_PROTEINS:
            if protein not in teacher_proteins or protein not in exp_proteins:
                continue
            t_idx = teacher_proteins.index(protein)
            e_idx = exp_proteins.index(protein)
            exp_rmse = scaled_rmse(teacher_at_exp[:, [t_idx]], exp_vals[:, [e_idx]], exp_scale[protein])[0]
            fid_rmse = scaled_rmse(student_traj[:, [t_idx]], teacher_traj[:, [t_idx]], teacher_scale[protein])[0]
            teacher_rows.append({"condition": condition, "protein": protein, "nrmse": exp_rmse})
            student_rows.append({"condition": condition, "protein": protein, "nrmse": fid_rmse})
            exp_rmse_values.append(exp_rmse)
            fid_rmse_values.append(fid_rmse)
        if exp_rmse_values:
            distribution_rows.append(
                {
                    "condition": condition,
                    "teacher_exp_nrmse": float(np.nanmedian(exp_rmse_values)),
                    "student_teacher_nrmse": float(np.nanmedian(fid_rmse_values)),
                }
            )
    return pd.DataFrame(teacher_rows), pd.DataFrame(student_rows), pd.DataFrame(distribution_rows)


def pivot_metric(df: pd.DataFrame, high: dict) -> tuple[np.ndarray, list[str]]:
    condition_order = [c for c in high["condition_names"] if c in set(df["condition"])]
    matrix = np.full((len(condition_order), len(KEY_PROTEINS)), np.nan)
    for i, condition in enumerate(condition_order):
        for j, protein in enumerate(KEY_PROTEINS):
            vals = df[(df["condition"] == condition) & (df["protein"] == protein)]["nrmse"]
            if len(vals):
                matrix[i, j] = float(vals.iloc[0])
    return matrix, condition_order


def plot_experimental_atlas(
    fig: plt.Figure,
    spec,
    high: dict,
    teacher_predictions: np.ndarray,
    student_predictions: np.ndarray,
    exp_series: dict[str, dict],
    exp_proteins: list[str],
) -> list[plt.Axes]:
    axes = []
    sub = spec.subgridspec(3, 4, hspace=0.35, wspace=0.22)
    teacher_proteins = high["protein_names"]
    for idx, (protein, condition) in enumerate(TRAJECTORY_PANELS):
        ax = fig.add_subplot(sub[idx // 4, idx % 4])
        axes.append(ax)
        if condition not in exp_series or protein not in exp_proteins or protein not in teacher_proteins:
            ax.axis("off")
            continue
        t_dense, teacher_traj = dense_condition_trajectory(high, teacher_predictions, condition)
        _, student_traj = dense_condition_trajectory(high, student_predictions, condition)
        exp = exp_series[condition]
        exp_idx = exp_proteins.index(protein)
        high_idx = teacher_proteins.index(protein)
        y = exp["median"][:, exp_idx]
        yerr = np.vstack([y - exp["lo"][:, exp_idx], exp["hi"][:, exp_idx] - y])
        ax.errorbar(
            exp["time"],
            y,
            yerr=yerr,
            fmt="o",
            color=base.COLORS["black"],
            mfc="white",
            mec=base.COLORS["black"],
            mew=0.8,
            ms=3.2,
            capsize=1.5,
            elinewidth=0.8,
            label="Experiment" if idx == 0 else None,
            zorder=3,
        )
        ax.plot(t_dense, teacher_traj[:, high_idx], color=base.COLORS["teacher"], lw=1.65, label="Teacher" if idx == 0 else None)
        ax.plot(t_dense, student_traj[:, high_idx], color=base.COLORS["student"], lw=1.85, label="Student" if idx == 0 else None)
        ax.set_title(base.display_name(protein).replace("\n", " "), pad=1.2, fontsize=6.8)
        ax.text(
            0.03,
            0.06,
            condition_short(condition),
            transform=ax.transAxes,
            fontsize=4.9,
            fontweight="bold",
            color=base.COLORS["mid"],
            ha="left",
            va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.3),
        )
        base.format_time_axis(ax, label=idx // 4 == 2, xmax=250)
        if idx // 4 != 2:
            ax.tick_params(labelbottom=False)
        if idx % 4 == 0:
            ax.set_ylabel("Signal", labelpad=1.0)
        else:
            ax.tick_params(labelleft=False)
        base.set_sparse_y(ax, 3)
        base.padded_ylim(ax, [y, exp["lo"][:, exp_idx], exp["hi"][:, exp_idx], teacher_traj[:, high_idx], student_traj[:, high_idx]], frac=0.12)
        base.style_axis(ax, grid=True)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(
        handles,
        labels,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.06),
        ncol=3,
        frameon=False,
        handlelength=1.0,
        columnspacing=0.55,
        labelspacing=0.1,
        borderpad=0.0,
    )
    axes[0].text(0.0, 1.32, "Experimental trajectory atlas", transform=axes[0].transAxes, fontsize=9.0, fontweight="bold")
    return axes


def protein_column_limits(
    high: dict,
    teacher_predictions: np.ndarray,
    student_predictions: np.ndarray,
    exp_series: dict[str, dict],
    exp_proteins: list[str],
    proteins: list[str],
    conditions: list[str],
) -> dict[str, tuple[float, float]]:
    limits: dict[str, tuple[float, float]] = {}
    teacher_proteins = high["protein_names"]
    for protein in proteins:
        values = []
        if protein not in teacher_proteins or protein not in exp_proteins:
            limits[protein] = (0.0, 1.0)
            continue
        high_idx = teacher_proteins.index(protein)
        exp_idx = exp_proteins.index(protein)
        for condition in conditions:
            if condition not in exp_series:
                continue
            _, teacher_traj = dense_condition_trajectory(high, teacher_predictions, condition)
            _, student_traj = dense_condition_trajectory(high, student_predictions, condition)
            exp = exp_series[condition]
            values.extend(
                [
                    teacher_traj[:, high_idx],
                    student_traj[:, high_idx],
                    exp["median"][:, exp_idx],
                    exp["lo"][:, exp_idx],
                    exp["hi"][:, exp_idx],
                ]
            )
        arr = np.concatenate([np.asarray(v, dtype=float).ravel() for v in values])
        arr = arr[np.isfinite(arr)]
        if len(arr) == 0:
            limits[protein] = (0.0, 1.0)
            continue
        lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
        pad = max(0.04, 0.10 * (hi - lo))
        limits[protein] = (lo - pad, hi + pad)
    return limits


def plot_condition_trajectory_grid(
    fig: plt.Figure,
    spec,
    high: dict,
    teacher_predictions: np.ndarray,
    student_predictions: np.ndarray,
    exp_series: dict[str, dict],
    exp_proteins: list[str],
    proteins: list[str],
    conditions: list[str],
    title: str,
    label: str,
) -> list[plt.Axes]:
    teacher_proteins = high["protein_names"]
    limits = protein_column_limits(high, teacher_predictions, student_predictions, exp_series, exp_proteins, proteins, conditions)
    sub = spec.subgridspec(len(conditions), len(proteins), hspace=0.16, wspace=0.16)
    axes: list[plt.Axes] = []
    for row, condition in enumerate(conditions):
        for col, protein in enumerate(proteins):
            ax = fig.add_subplot(sub[row, col])
            axes.append(ax)
            missing = condition not in exp_series or protein not in exp_proteins or protein not in teacher_proteins
            if missing:
                ax.axis("off")
                continue
            t_dense, teacher_traj = dense_condition_trajectory(high, teacher_predictions, condition)
            _, student_traj = dense_condition_trajectory(high, student_predictions, condition)
            exp = exp_series[condition]
            exp_idx = exp_proteins.index(protein)
            high_idx = teacher_proteins.index(protein)
            y = exp["median"][:, exp_idx]
            yerr = np.vstack([y - exp["lo"][:, exp_idx], exp["hi"][:, exp_idx] - y])
            ax.errorbar(
                exp["time"],
                y,
                yerr=yerr,
                fmt="o",
                color=base.COLORS["black"],
                mfc="white",
                mec=base.COLORS["black"],
                mew=0.65,
                ms=2.35,
                capsize=1.1,
                elinewidth=0.68,
                label="Experiment" if row == 0 and col == 0 else None,
                zorder=3,
            )
            ax.plot(
                t_dense,
                teacher_traj[:, high_idx],
                color=base.COLORS["teacher"],
                lw=1.28,
                label="Teacher" if row == 0 and col == 0 else None,
                zorder=2,
            )
            ax.plot(
                t_dense,
                student_traj[:, high_idx],
                color=base.COLORS["student"],
                lw=1.50,
                label="Student" if row == 0 and col == 0 else None,
                zorder=2,
            )
            ax.set_ylim(*limits[protein])
            ax.set_xlim(-4, 250)
            ax.xaxis.set_major_locator(FixedLocator([0, 60, 120, 240]))
            ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
            ax.set_xticklabels(["0", "60", "120", "240"] if row == len(conditions) - 1 else [])
            ax.yaxis.set_major_locator(MaxNLocator(2))
            if col == 0:
                ax.set_ylabel(
                    base.condition_label(condition),
                    rotation=90,
                    ha="center",
                    va="center",
                    fontsize=5.2,
                    fontweight="bold",
                    color="#444444",
                    labelpad=5.0,
                )
                ax.tick_params(labelleft=True, labelsize=5.0)
            else:
                ax.tick_params(labelleft=False)
            if row == 0:
                ax.set_title(
                    base.display_name(protein).replace("\n", " "),
                    fontsize=6.2,
                    fontweight="bold",
                    color="black",
                    pad=2.5,
                )

            ax.tick_params(width=0.75, length=1.8, pad=0.7, labelsize=5.0)
            for tick in ax.get_xticklabels() + ax.get_yticklabels():
                tick.set_fontweight("bold")
            base.style_axis(ax, grid=True)
    handles, labels = axes[0].get_legend_handles_labels()
    # Place legend on the bottom-right subplot
    legend_ax = axes[-1]
    legend_ax.legend(
        handles,
        labels,
        loc="lower right",
        frameon=False,
        handlelength=1.0,
        columnspacing=0.55,
        labelspacing=0.1,
        borderpad=0.0,
        fontsize=5.7,
    )
    return axes


def build_trajectory_atlas(
    high: dict,
    teacher_predictions: np.ndarray,
    student_predictions: np.ndarray,
    x_exp: np.ndarray,
    y_exp: np.ndarray,
    info_exp: dict,
    conditions: list[str],
    proteins: list[str],
    title: str,
    stem: str,
) -> None:
    exp_series = all_condition_series(x_exp, y_exp, info_exp)
    fig = plt.figure(figsize=FIGSIZE)
    outer = fig.add_gridspec(
        1,
        1,
        left=0.055,
        right=0.985,
        bottom=0.062,
        top=0.90,
    )
    axes = plot_condition_trajectory_grid(
        fig,
        outer[0, 0],
        high,
        teacher_predictions,
        student_predictions,
        exp_series,
        info_exp["protein_names"],
        proteins,
        conditions,
        title,
        "a",
    )

    # 统一放置标题
    bbox = outer[0, 0].get_position(fig)
    y = bbox.y1 + 0.012
    x_title = bbox.x0
    fig.text(x_title, y, title.replace("Supplementary ", ""), fontsize=9.5, fontweight="bold", ha="left", va="bottom")

    fig.canvas.draw()

    # Place a shared x-axis label "Time (min)" below the bottom row
    n_cols = len(proteins)
    n_rows = len(conditions)
    bottom_row_axes = axes[(n_rows - 1) * n_cols: n_rows * n_cols]
    left_x = min(ax.get_position().x0 for ax in bottom_row_axes)
    right_x = max(ax.get_position().x1 for ax in bottom_row_axes)
    bottom_y = min(ax.get_position().y0 for ax in bottom_row_axes)
    fig.text(
        (left_x + right_x) / 2,
        bottom_y - 0.012,
        "Time (min)",
        ha="center",
        va="top",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )

    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", facecolor="white")
    fig.savefig(PANEL_DIR / f"{stem}_preview.png", facecolor="white", dpi=300)
    plt.close(fig)


def build_figures() -> None:
    warnings.filterwarnings("ignore")
    configure_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PANEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading high-resolution predictions and checkpoints...", flush=True)
    high, teacher_predictions, student_predictions, teacher_bundle, student_bundle = load_predictions()
    print("Loading experimental MCF7 data...", flush=True)
    x_exp, y_exp, info_exp = load_experimental()

    print("Building ligand-response trajectory atlas...", flush=True)
    build_trajectory_atlas(
        high,
        teacher_predictions,
        student_predictions,
        x_exp,
        y_exp,
        info_exp,
        LIGAND_TRAJECTORY_CONDITIONS,
        CORE_TRAJECTORY_PROTEINS,
        "Supplementary HPN-DREAM ligand-response trajectory atlas",
        "hpn_dream_supp_ligand_trajectory_atlas",
    )

    print("Building inhibitor-response trajectory atlas...", flush=True)
    build_trajectory_atlas(
        high,
        teacher_predictions,
        student_predictions,
        x_exp,
        y_exp,
        info_exp,
        PERTURBATION_TRAJECTORY_CONDITIONS,
        DOWNSTREAM_TRAJECTORY_PROTEINS,
        "Supplementary HPN-DREAM inhibitor-response trajectory atlas",
        "hpn_dream_supp_inhibitor_trajectory_atlas",
    )
    print(f"Saved trajectory-focused supplementary figures to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    build_figures()
