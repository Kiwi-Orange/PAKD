"""Reconstruct Table 2 and the POLLU closure diagnostics from Source Data."""

import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def run(data, out):
    out.mkdir(exist_ok=True, parents=True)

    def read(path):
        return pd.read_csv(data / path, float_precision="round_trip")

    keys = ["study_case", "canonical_method"]
    runs = read("Tables/Table_2_RMSE_by_seed.csv")
    published = read("Tables/Table_2_RMSE.csv").set_index(keys)
    if runs.duplicated(keys + ["seed"]).any():
        raise ValueError("Duplicate seed for a method")
    scores = runs.groupby(keys)[["macro_rmse", "full_rmse"]].agg(["mean", "std"])
    scores.columns = [name + "_" + ("sd" if op == "std" else op) for name, op in scores.columns]
    scores = scores.loc[published.index]
    np.testing.assert_allclose(scores, published[scores.columns], rtol=1e-10, equal_nan=True)
    scores.to_csv(out / "table_2.csv")
    q = read("Fig_S2/a_all_conditions_recomputed.csv")
    flags = read("Fig_S2/ab_qssa_solver.csv")
    q = q.merge(flags, on=["condition_id", "time_s"], how="left", validate="many_to_one")
    np.testing.assert_equal(
        [
            len(q),
            len(flags),
            int(flags.sequential_fallback.sum()),
            int(q.sequential_fallback.isna().sum()),
        ],
        [240000, 12000, 104, 0],
    )
    methods = ["qssa", "teacher", "student"]
    err = q[methods].subtract(q.bdf, axis="index")
    sums = err.pow(2).groupby(q.species).sum()
    rmse = (sums.div(q.groupby("species").size(), axis="index")) ** 0.5
    target = read("Fig_S2/a_rmse_comparison.csv").pivot(
        index="species", columns="method", values="rmse_recomputed"
    )
    np.testing.assert_allclose(rmse, target.loc[rmse.index, methods], rtol=1e-9, atol=1e-12)
    rmse["fallback_share"] = err.qssa.pow(2).where(q.sequential_fallback.eq(1), 0).groupby(
        q.species
    ).sum() / sums.qssa.replace(0, np.nan)
    print(
        "Fraction of QSSA squared error at fallback points\n",
        rmse.loc[["y6", "y10"], "fallback_share"],
    )
    rmse.to_csv(out / "pollu_by_species.csv")
    base = q.condition_id.eq(1)
    mae = err.loc[base].abs().groupby(q.time_s).mean()
    target = read("Fig_S2/b_base_mean_absolute_error.csv")
    np.testing.assert_allclose(mae, target[[k + "_mae" for k in methods]], rtol=1e-8, atol=1e-11)
    mae.to_csv(out / "pollu_base_mae.csv")
    fig, ax = plt.subplots(figsize=(6.6, 3.8), layout="constrained")
    for k, c in zip(methods, ["#37836c", "#226b9e", "#ce4130"]):
        ax.loglog(mae.index, mae[k], label=k.upper() if k == "qssa" else k.title(), c=c, lw=1.5)
    ax.set(
        xlabel="Time (s)", ylabel="Mean absolute error", title="POLLU · base initial condition"
    )
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "pollu_errors.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.data, a.out)
