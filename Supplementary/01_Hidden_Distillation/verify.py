"""Recompute Figure S1 from trajectories, per-condition errors and query cutoffs."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def run(data, out):
    out.mkdir(exist_ok=True, parents=True)
    folder = data / "Fig_S1"

    def read(name):
        return pd.read_csv(folder / name, float_precision="round_trip")

    traj = read("../Fig_2/a_d_e_all_test_trajectories.csv")
    reported = read("a_b_c_test_errors.csv")
    errors = []
    for row in reported.itertuples():
        batch = traj.loc[traj.test_id == row.test_id]
        ref = batch[["reference_" + key for key in ("E", "S", "ES", "P")]].to_numpy()
        early = batch.time_s.to_numpy() <= row.cutoff_s
        result = {"test_id": row.test_id}
        for method in ("teacher", "student", "qssa"):
            pred = batch[[method + "_" + key for key in ("E", "S", "ES", "P")]].to_numpy()
            for name, mask in (("full", slice(None)), ("at_or_before", early), ("after", ~early)):
                key = method + "_rmse_" + name
                result[key] = np.sqrt(np.mean((pred[mask] - ref[mask]) ** 2))
                np.testing.assert_allclose(result[key], getattr(row, key), rtol=1e-8)
        errors.append(result)
    pd.DataFrame(errors).to_csv(out / "test_errors.csv", index=False)
    d = read("d_by_condition.csv")
    e = read("e_by_condition.csv")
    paired = read("d_e_paired.csv")
    for i, r in paired.iterrows():
        for arm in ("full", "no_hidden"):
            if r.panel == "d":
                site = d[(d.seed == r.seed) & (d.arm == arm)]
                value = 100 * np.sqrt(site.feature_mse.mean() / site.constant_feature_mse.mean())
            else:
                site = e[(e.seed == r.seed) & (e.arm == arm) & (e.cohort == r.cohort)]
                value = np.sqrt(np.mean(site.P_RMSE**2))
            np.testing.assert_equal(site.condition_id.nunique(), int(r.n_IC))
            np.testing.assert_allclose(value, r[arm], rtol=1e-9)
            paired.loc[i, arm] = value
    paired.to_csv(out / "paired.csv", index=False)
    hist = read("f_histogram.csv")
    cuts = read("f_query_cutoffs.csv")
    np.testing.assert_array_equal(
        np.histogram(cuts.log10_cutoff_s, np.r_[hist.left_log10_s, hist.right_log10_s.iloc[-1]])[
            0
        ],
        hist["count"],
    )
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), layout="constrained")
    for ax, ((panel, cohort), sub) in zip(axes, paired.groupby(["panel", "cohort"], sort=False)):
        for r in sub.itertuples():
            ax.plot([0, 1], [r.no_hidden, r.full], color="#98a9bb", lw=1.5)
        for j, key in enumerate(["no_hidden", "full"]):
            ax.scatter([j] * len(sub), sub[key], color=["#46647e", "#c54135"][j], zorder=3)
            ax.hlines(sub[key].mean(), j - 0.12, j + 0.12, color="#162537", lw=2.5, zorder=4)
        ax.set(
            xticks=[0, 1],
            xticklabels=["Control", "Full"],
            xlim=(-0.4, 1.4),
            title=f"{cohort} · {sub.n_IC.iloc[0]} ICs",
            ylabel=sub.metric.iloc[0],
        )
    axes[-1].bar(
        hist.left_log10_s,
        hist["count"],
        width=hist.right_log10_s - hist.left_log10_s,
        align="edge",
        color="#408a91",
        edgecolor="white",
    )
    axes[-1].set(xlabel="log₁₀(cutoff / s)", ylabel="Count", title="250 query sequences")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "diagnostics.png", dpi=190)
    plt.close(fig)
    print(paired.groupby(["panel", "cohort"])[["full", "no_hidden"]].mean().round(5))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.data, a.out)
