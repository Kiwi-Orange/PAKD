"""Recompute Figure S17 from signed predictions and reference fractions."""

import argparse
from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-13)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    base = args.data / "Fig_S17"
    p = json.loads(Path(__file__).with_name("protocol.json").read_text())
    frame = pd.read_csv(base / "a_d_f_time_series.csv", float_precision="round_trip")
    times = frame.time_day.to_numpy()
    check(times, (np.arange(3200) + 0.5) * 0.05)
    check(frame.beta_per_day, 0.15 + 0.45 * np.exp(-times / 5))
    check(frame.gamma_per_day, 0.1)
    mask = times >= p["macro_start"]
    check(mask, frame.macro_window)
    assert mask.sum() == 2900
    labels = p["species"]
    truth = frame[["reference_" + s for s in labels]].to_numpy()
    check(truth.sum(axis=1), 1.0)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), layout="constrained")
    for j, s in enumerate(labels):
        ax = axes[0, j]
        ax.plot(times, truth[:, j], color="black", label="Reference", lw=2.7)
        ax.set(title=s, ylabel="Population fraction")
    axes[1, 0].plot(times, frame.beta_per_day, label=r"$\beta(t)$", color="#38609e")
    axes[1, 0].plot(times, frame.gamma_per_day, label=r"$\gamma$", color="#e17038")
    axes[1, 0].set(ylabel="Rate per day")
    axes[1, 0].legend(frameon=False)
    rows = []
    for k, (method, color) in enumerate(
        [("Teacher", "#287db5"), ("Student", "#ce482b")]
    ):
        prefix = method.lower()
        predictions = []
        instantaneous = []
        per_run = []
        for seed in p["seeds"]:
            y = frame[[f"{prefix}_seed{seed}_{s}" for s in labels]].to_numpy()
            predictions.append(y)
            squared = (y - truth) ** 2
            by_time = np.sqrt(squared.mean(axis=1))
            check(by_time, frame[f"{prefix}_seed{seed}_instantaneous_RMSE"])
            instantaneous.append(by_time)
            errors = [
                *np.sqrt(squared[mask].mean(axis=0)),
                np.sqrt(squared[mask].mean()),
            ]
            per_run.append(errors)
            for s, value in zip([*labels, "all"], errors):
                rows.append(dict(method=method, seed=seed, species=s, rmse=value))
        mean_y = np.mean(predictions, axis=0)
        for j, s in enumerate(labels):
            check(mean_y[:, j], frame[f"{prefix}_mean_{s}"])
            axes[0, j].plot(
                times,
                mean_y[:, j],
                label=method,
                color=color,
                lw=1.5,
                ls=["--", ":"][k],
            )
        mean_inst = np.mean(instantaneous, axis=0)
        check(mean_inst, frame[f"{prefix}_mean_instantaneous_RMSE"])
        axes[1, 2].semilogy(times, mean_inst, color=color, label=method)
        axes[1, 2].set(ylabel="Instantaneous RMSE")
        axes[1, 1].bar(
            np.arange(4) + (k - 0.5) * 0.37,
            np.mean(per_run, axis=0),
            width=0.37,
            yerr=np.std(per_run, axis=0, ddof=1),
            capsize=3,
            color=color,
            label=method,
        )
    for ax in axes.flat:
        if ax is axes[1, 1]:
            ax.set_xticks(range(4), [*labels, "All"])
            ax.set(ylabel="Macro RMSE")
        else:
            ax.axvline(p["macro_start"], color="0.5", lw=1, ls="--")
            ax.set(xlabel="Time (days)")
    axes[0, 0].legend(frameon=False)
    axes[1, 1].set_ylim(0, axes[1, 1].get_ylim()[1] * 1.3)
    axes[1, 1].legend(frameon=False, ncol=2, loc="upper center")
    runs = pd.DataFrame(rows).set_index(["method", "seed", "species"]).sort_index()
    expected = (
        pd.read_csv(base / "e_RMSE_by_run.csv").set_index(runs.index.names).sort_index()
    )
    assert runs.index.equals(expected.index) and (expected.window == "macro").all()
    check(expected.n_time_nodes, mask.sum())
    check(runs.rmse, expected.rmse)
    summary = runs.groupby(["method", "species"]).rmse.agg(["mean", "std"])
    target = (
        pd.read_csv(base / "e_RMSE_summary.csv")
        .set_index(summary.index.names)
        .sort_index()
    )
    assert summary.index.equals(target.index) and (target.window == "macro").all()
    check(target.n_seeds, len(p["seeds"]))
    check(target.query_count, mask.sum())
    check(target.macro_start_day, p["macro_start"])
    check(summary, target[["rmse_mean", "rmse_sample_sd"]])
    runs.to_csv(args.out / "s17_runs.csv")
    summary.to_csv(args.out / "s17_summary.csv")
    fig.savefig(args.out / "s17.png", dpi=160)
    plt.close(fig)
    print("S17 verified across all three seeds.")
    print(summary)


if __name__ == "__main__":
    main()
