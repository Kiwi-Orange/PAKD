"""Recompute the MM and POLLU weighting controls from the source tables."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.testing import assert_allclose

SEEDS = [42, 142, 242]
SPECIES = ["E", "S", "C", "P"]
GROUPS = ["original_hmm", "fixed_log", "uniform", "direct_truth"]
LABELS = ["HMM", "Log", "Uniform", "Direct truth"]
COLORS = ["#c73f3f", "#2373ae", "#528a62", "#70619d"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def summarize(panel, group, species, values):
    return dict(
        panel=panel,
        group=group,
        species=species,
        mean=values.mean(),
        sample_SD=values.std(ddof=1),
        **{f"seed_{s}": v for s, v in zip(SEEDS, values)},
    )


def mm(data, out, axes):
    table = read(data / "a_e_MM_trajectories.csv")
    endpoints = read(data / "mm_transient_retention_posthoc.csv")
    assert endpoints.boundary_s.nunique() == 1
    boundary = endpoints.boundary_s.iloc[0]
    ratios, scores = [], []
    for i, name in enumerate(SPECIES):
        ax = axes[i]
        for j, group in enumerate(GROUPS):
            v = table[(table.species == name) & (table.group == group)].sort_values("time_seconds")
            pred = v[[f"student_seed{s}" for s in SEEDS]].to_numpy()
            truth = v.reference.to_numpy()
            times = v.time_seconds.to_numpy()
            slow = times > boundary
            assert len(times) == 1001 and (np.diff(times) > 0).all() and slow.sum() == 578
            assert np.array_equal(slow, v.in_slow_window)
            # Archived display summaries were computed in single precision.
            assert_allclose(pred.astype("float32").mean(1), v.student_mean, rtol=2e-6, atol=1e-5)
            assert_allclose(
                pred.astype("float32").std(1, ddof=1), v.student_sample_SD, rtol=2e-6, atol=1e-5
            )
            diff = pred[slow] - truth[slow, None]
            scores.append(summarize("e", group, name, np.sqrt((diff**2).mean(0))))
            last = np.flatnonzero(~slow)[-1]
            retained = np.abs((pred[last] - pred[0]) / (truth[last] - truth[0]))
            for seed, ratio in zip(SEEDS, retained):
                ratios.append(
                    dict(group=group, seed=seed, species=name, absolute_net_fast_change_ratio=ratio)
                )
            if j == 0:
                ax.semilogx(times, truth, "k:", lw=2, label="Reference")
            if j < 2:
                ax.plot(times, pred.mean(1), color=COLORS[j], label=LABELS[j])
        ax.axvline(boundary, lw=1, color="0.6", ls="--")
        ax.set(xlabel="Time (s)", ylabel="ES" if name == "C" else name)
    axes[0].legend(frameon=False, loc="best", fontsize=8)
    keys = ["group", "seed", "species"]
    rebuilt = pd.DataFrame(ratios).set_index(keys).sort_index()
    target = endpoints.set_index(keys).sort_index()
    pd.testing.assert_index_equal(rebuilt.index, target.index)
    assert_allclose(rebuilt.absolute_net_fast_change_ratio, target.absolute_net_fast_change_ratio)
    rebuilt.to_csv(out / "MM_endpoint_ratios.csv")
    return scores


def pollu(data, out):
    times = read(data / "f_POLLU_errors_by_time.csv")
    species = read(data / "f_POLLU_errors_by_species.csv")
    ref = read(data / "f_POLLU_reference.csv")
    posthoc = read(data / "pollu_early_window_posthoc.csv").set_index(["group", "seed", "window"])
    assert len(ref) == 4999 and len(times) == 4999 * 12 and len(species) == 20 * 48
    rows = []
    for (group, seed), v in times.groupby(["group", "seed"]):
        v = v.sort_values("time_seconds")
        assert_allclose(v.time_seconds, ref.time_seconds)
        t = v.time_seconds.to_numpy()
        assert np.array_equal(t >= 1e-4, v.in_slow_window)
        windows = {
            "macro_t_ge_1e_4": t >= 1e-4,
            "full": t > 0,
            "early_complement_of_prespecified_macro": t < 1e-4,
            "aux_before_preexisting_operational_reference": t < 5.568289607596631e-7,
        }
        for window, mask in windows.items():
            s = species[(species.group == group) & (species.seed == seed) & (species.window == window)]
            n = 20 * mask.sum()
            assert s.species.nunique() == 20 and (s.n_times == mask.sum()).all()
            rmse = np.sqrt(v.loc[mask, "sse_20_species"].sum() / n)
            assert_allclose(rmse, np.sqrt(s.sum_squared_error.sum() / n))
            nrmse = np.sqrt((s.sum_squared_error / s.normalization_scale**2).sum() / n)
            negative = v.loc[mask, "negative_count"].sum() / n
            assert_allclose(negative, s.negative_count.sum() / n)
            gold = posthoc.loc[(group, seed, window)]
            assert_allclose([rmse, nrmse, negative], [gold.rmse, gold.nrmse, gold.negative_fraction])
            rows.append(
                dict(
                    group=group,
                    seed=seed,
                    window=window,
                    rmse=rmse,
                    nrmse=nrmse,
                    negative_fraction=negative,
                )
            )
    result = pd.DataFrame(rows)
    result.to_csv(out / "POLLU_windows.csv", index=False)
    macro = result[result.window == "macro_t_ge_1e_4"]
    return [
        summarize("f", group, "all20pooled", block.set_index("seed").loc[SEEDS, "rmse"].to_numpy())
        for group, block in macro.groupby("group")
    ]


def verify(data, out):
    out.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(13, 6), layout="constrained")
    axes = fig.subplot_mosaic([list("abcd"), list("eeff")])
    scores = mm(data, out, [axes[k] for k in "abcd"]) + pollu(data, out)
    keys = ["panel", "group", "species"]
    table = pd.DataFrame(scores).set_index(keys).sort_index()
    gold = read(data / "e_f_RMSE.csv").set_index(keys).sort_index()
    pd.testing.assert_index_equal(table.index, gold.index)
    for col in table:
        assert_allclose(table[col], gold[col], rtol=1e-6)
    table.to_csv(out / "S10_RMSE.csv")
    for i, group in enumerate(GROUPS):
        v = table.loc[("e", group)].loc[SPECIES]
        axes["e"].bar(
            np.arange(4) + (i - 1.5) * 0.2,
            v["mean"],
            0.19,
            yerr=v.sample_SD,
            color=COLORS[i],
            label=LABELS[i],
            capsize=2,
        )
    axes["e"].set_xticks(np.arange(4), ["E", "S", "ES", "P"])
    axes["e"].legend(ncols=2, fontsize=8, frameon=False)
    axes["e"].set(ylabel="MM slow RMSE", ylim=(0, 9))
    v = (
        table.loc["f"]
        .reset_index()
        .set_index("group")
        .loc[["hmm", "log_time", "uniform", "direct_truth"]]
    )
    axes["f"].bar(LABELS, v["mean"], yerr=v.sample_SD, capsize=3, color=COLORS)
    axes["f"].set_ylabel("POLLU slow RMSE")
    for key, ax in axes.items():
        ax.set_title(key, loc="left", fontweight="bold")
    fig.savefig(out / "S10.png", dpi=180)
    plt.close(fig)
    print("Verified S10a–f, MM endpoint ratios and four POLLU windows.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    verify(args.data / "Fig_S10", args.out)
