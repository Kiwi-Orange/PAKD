"""Recompute the statistics plotted in supplementary figures S8 and S9."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def sampling(data, out):
    """Recompute S8a,b at the condition level and S8c-e at the fit level."""
    a = read(data / "a_student_per_condition_metrics.csv")
    b = read(data / "b_boundary_per_condition_metrics.csv")
    keys = ["m", "repeat", "condition_index"]
    assert a.valid.all() and b.valid.all() and len(a) == len(b) == 3000
    assert a.set_index(keys).index.is_unique and b.set_index(keys).index.is_unique
    assert a.set_index(keys).index.sort_values().equals(b.set_index(keys).index.sort_values())
    ref = read(data / "a_b_initial_conditions.csv").set_index("condition_index")
    for frame, column in [(a, "boundary_time_seconds"), (b, "t_ref_1pct")]:
        assert_allclose(frame[column], ref.loc[frame.condition_index, "slow_boundary_seconds"])
    scale = read(data / "a_evaluation_scales.csv").iloc[0]
    errors = np.column_stack([a[f"slow_rmse_{s}"] / scale[s] for s in scale.index])
    a["mse"] = (errors**2).mean(1)
    assert_allclose(np.sqrt(a.mse), a.slow_nrmse)
    b["error"] = abs(np.log10(b.t_hat / b.t_ref_1pct))
    assert_allclose(b.error, b.abs_log10_error_1pct)
    b["log_time"] = np.log10(b.t_hat)
    spreads = b.groupby(["m", "condition_index"]).log_time.std()
    ref_sd = read(data / "b_stability_per_condition.csv").set_index(["m", "condition_index"])
    assert_allclose(spreads, ref_sd.loc[spreads.index, "sd_log10_boundary"])
    stability = spreads.groupby(level=0).median()

    c = read(data / "c_POLLU_hmm_bic_extended.csv")
    assert len(c) == 100 and c.valid.sum() == 86
    assert (c.n_observations == 4999).all() and (c.n_features == 22).all()
    count = c.K**2 - 1 + 2 * c.K * c.n_features
    assert_allclose(count, c.n_parameters)
    bic = -2 * c.log_likelihood + count * np.log(c.n_observations)
    assert_allclose(bic, c.bic, equal_nan=True)
    c["score"] = bic.where(c.valid)
    d = read(data / "d_POLLU_student_k_slow.csv")
    e = read(data / "e_POLLU_hmm_k_boundary.csv")
    assert (e.identified == (e.K > 1)).all()
    e["error"] = abs(np.log10(e.boundary_seconds / e.reference_seconds))
    assert_allclose(e.error, e.absolute_log10_error, equal_nan=True)

    grouped = {
        "a": np.sqrt(a.groupby(keys[:2]).mse.mean()),
        "b": b.groupby(keys[:2]).error.mean(),
        "c": c.set_index(["K", "seed"]).score,
        "d": d.set_index(["K", "seed"]).primary_nrmse,
        "e": e.set_index(["K", "seed"]).error,
    }
    rows = []
    for panel, values in grouped.items():
        for (x, identity), value in values.items():
            rows.append((panel, x, str(identity), value))
    rows.extend(("b", x, "aggregate", v) for x, v in stability.items())
    raw = pd.DataFrame(rows, columns=["panel", "x", "identity", "value"])
    cols = ["panel", "x", "identity"]
    target = read(data / "a_e_plot_data.csv").set_index(cols).sort_index()
    rebuilt = raw.set_index(cols).sort_index()
    pd.testing.assert_index_equal(rebuilt.index, target.index)
    assert_allclose(rebuilt.value, target.value, equal_nan=True)
    raw.to_csv(out / "S8_individual.csv", index=False)

    results = []
    for (panel, x, metric), block in target.groupby(["panel", "x", "metric"]):
        v = rebuilt.loc[block.index, "value"].dropna()
        result = dict(panel=panel, x=x, metric=metric, n_rows=len(block), n_valid=len(v))
        if panel == "c":
            result.update(best_BIC=v.min())
        elif panel == "e":
            result.update(
                median=v.median() if len(v) else np.nan, q25=v.quantile(0.25), q75=v.quantile(0.75)
            )
        elif len(v) == 1:
            result.update(median=v.iloc[0])
        else:
            result.update(mean=v.mean(), sample_SD=v.std())
        results.append(result)
    idx = ["panel", "x", "metric"]
    result = pd.DataFrame(results).set_index(idx).sort_index()
    gold = read(data / "a_e_summaries.csv").set_index(idx).sort_index()
    pd.testing.assert_index_equal(result.index, gold.index)
    for col in result:
        assert_allclose(result[col], gold[col], equal_nan=True)
    result.to_csv(out / "S8_summary.csv")

    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), layout="constrained")
    ylabels = [
        "Slow NRMSE",
        "Boundary error (decades)",
        "Best valid BIC",
        "Slow NRMSE",
        "Boundary error (decades)",
    ]
    for ax, (panel, values), ylabel in zip(axes, grouped.items(), ylabels):
        g = values.groupby(level=0)
        if panel == "c":
            ax.plot(g.min(), "o-")
        elif panel == "e":
            med = g.median().dropna()
            ax.errorbar(
                med.index,
                med,
                yerr=[med - g.quantile(0.25).dropna(), g.quantile(0.75).dropna() - med],
                fmt="o-",
                capsize=3,
            )
            ax.set_xticks([2, 3, 4])
        else:
            ax.errorbar(g.mean().index, g.mean(), yerr=g.std(), fmt="o-", capsize=3)
        if panel == "b":
            ax.plot(stability, "s--", label="Median SD")
            ax.legend(frameon=False)
        if panel in "ab":
            ax.set_xscale("log")
        ax.set(xlabel="MM queries" if panel in "ab" else "POLLU states", ylabel=ylabel)
        ax.set_title(panel, loc="left", fontweight="bold")
    fig.savefig(out / "S8.png", dpi=180)
    plt.close(fig)


def grid(data, out):
    runs = read(data / "grid_terminal_censoring.csv")
    assert len(runs) == 30 and runs.terminal_right_censored.all()
    assert runs.full_terminal_mean_lifetime.isna().all()
    assert (runs.groupby("grid_id").seed.nunique() == 3).all()
    info = read(data / "grid_panels.csv").set_index("grid_id")
    gold = read(data / "grid_scalar_summary.csv").set_index(["grid_id", "metric"])
    rows = []
    for (grid_id, metric), expected in gold.iterrows():
        values = runs.loc[runs.grid_id == grid_id, metric]
        logs = np.log10(values)
        mu, sd = logs.mean(), logs.std()
        stats = dict(
            arithmetic_mean=values.mean(),
            sample_SD=values.std(),
            geometric_mean=10**mu,
            log10_mean=mu,
            log10_sample_SD=sd,
            log_lower=10 ** (mu - sd),
            log_upper=10 ** (mu + sd),
        )
        for key, value in stats.items():
            assert_allclose(value, expected[key], atol=1e-19)
        rows.append(dict(grid_id=grid_id, metric=metric, **stats))
    summary = pd.DataFrame(rows).set_index(["grid_id", "metric"])
    summary.to_csv(out / "S9_summary.csv")
    curves = read(data / "g_i_weight_curves.csv")
    assert len(curves) == 40010 and (curves.groupby("grid_id").size() == 4001).all()
    weights = curves[[f"weight_seed{s}" for s in (42, 142, 242)]]
    assert_allclose(weights.mean(1), curves.weight_mean)
    assert_allclose(weights.std(axis=1), curves.weight_sample_SD, atol=1e-14)
    curves["weight_mean"] = weights.mean(1)
    fig, axes = plt.subplots(3, 3, figsize=(11, 8), layout="constrained")
    for j, (key, xlabel) in enumerate(
        zip(["n_points", "t_start_seconds", "t_end_seconds"], ["Query count", "Start (s)", "End (s)"])
    ):
        selected = info[info.panels.str.contains("abc"[j])].sort_values(key)
        for i, metric in enumerate(["transition_time", "early_occupancy_common"]):
            ax = axes[i, j]
            stats = summary.xs(metric, level="metric").loc[selected.index]
            mid = stats.geometric_mean
            ax.errorbar(
                selected[key],
                mid * 1e6,
                yerr=[(mid - stats.log_lower) * 1e6, (stats.log_upper - mid) * 1e6],
                fmt="o-",
                capsize=3,
            )
            ax.set(xscale="log", xlabel=xlabel, ylabel=["Transition (µs)", "Early occupancy (µs)"][i])
        for grid_id, row in selected.iterrows():
            v = curves[curves.grid_id == grid_id]
            axes[2, j].semilogx(v.time_seconds, v.weight_mean, label=f"{row[key]:g}")
        axes[2, j].set(xlabel="Time (s)", ylabel="Mean weight")
        axes[2, j].legend(frameon=False, fontsize=8, title=xlabel)
    for ax, letter in zip(axes.flat, "abcdefghi"):
        ax.set_title(letter, loc="left", fontweight="bold")
    fig.savefig(out / "S9.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sampling(args.data / "Fig_S8", args.out)
    grid(args.data / "Fig_S9", args.out)
    print("Verified S8a–e and S9a–i.")
