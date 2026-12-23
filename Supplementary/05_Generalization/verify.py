"""Recompute MM parity statistics and paired slow-window errors (Figs. S11–S13)."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import pandas as pd

SPECIES = ("E", "S", "C", "P")
METHODS = ("teacher", "student")


def read(file):
    return pd.read_csv(file, float_precision="round_trip")


def verify_points(points, states):
    counts = points.groupby("state_id").size()
    assert counts.index.equals(states.index)
    assert not points.duplicated(["state_id", "time_index"]).any()
    assert (
        points.time_seconds > points.state_id.map(states.slow_boundary_seconds)
    ).all()
    t = np.geomspace(1e-8, 100.0, 1001)
    np.testing.assert_allclose(
        points.time_seconds, t[points.time_index], rtol=1e-13, atol=0
    )
    np.testing.assert_array_equal(
        counts, len(t) - np.searchsorted(t, states.slow_boundary_seconds, side="right")
    )


def frames(base, checkpoints, out):
    ic = base / "Fig_S11"
    rate = base / "Fig_S12"
    states = read(ic / "initial_conditions.csv").set_index("state_id").sort_index()
    common = read(rate / "initial_conditions.csv").set_index("state_id").sort_index()
    cols = ["E0", "S0", "C0", "P0"]
    assert len(states) == 120 and len(common) == 24
    np.testing.assert_array_equal(states.loc[common.index, cols], common[cols])
    points = read(ic / "a_p_raw_slow_points.csv")
    predictions = read(rate / "a_p_shared_predictions.csv")
    verify_points(points, states)
    verify_points(predictions, common)
    if checkpoints:
        from checkpoints import infer

        times, pred = infer(states[cols].to_numpy())
        np.savez_compressed(
            out / "inference.npz", time=times, state_id=states.index.to_numpy(), **pred
        )
        for frame in (points, predictions):
            i = states.index.get_indexer(frame.state_id)
            for method in METHODS:
                y = pred[method][i, frame.time_index.to_numpy()]
                saved = frame[[f"{method}_{s}" for s in SPECIES]].to_numpy()
                np.testing.assert_allclose(y, saved, rtol=2e-5, atol=0.002)
                print(
                    method,
                    len(y),
                    "rows, max absolute difference",
                    np.max(np.abs(y - saved)),
                )
    points = points.join(states, on="state_id")
    points["config_id"] = "nominal"
    refs = read(rate / "a_p_numerical_references.csv")
    configs = read(rate / "rate_configurations.csv").set_index("config_id")
    assert configs.index.is_unique and len(configs) == 19
    assert set(refs.config_id) == set(configs.index)
    assert not refs.duplicated(["config_id", "state_id", "time_index"]).any()
    pairs = refs.merge(
        predictions,
        on=["state_id", "time_index"],
        suffixes=("", "_prediction"),
        validate="many_to_one",
    )
    assert len(pairs) == len(refs) == 19 * len(predictions)
    np.testing.assert_array_equal(pairs.time_seconds, pairs.time_seconds_prediction)
    pairs = pairs.join(configs, on="config_id")
    pairs["parity_group"] = pairs["direction"] = pairs.parameter
    pairs["distance_percent"] = pairs.signed_percent
    return {"initial_condition": points, "rate_mismatch": pairs}


def scores(frame):
    # First average inside a trajectory. Each (configuration, state) contributes equally.
    cols = ["direction", "distance_percent", "parity_group", "config_id", "state_id"]
    values = frame[cols].copy()
    for method in METHODS:
        for s in SPECIES:
            name = f"{method}_{s}"
            values[name] = (frame[name] - frame["reference_" + s]) ** 2
    return values.groupby(cols, dropna=False, as_index=False).mean()


def parity(frame, mse, path, out):
    expected = read(path / "a_p_display_counts_RMSE.csv")
    assert len(expected) == 32
    rows = []
    for r in expected.itertuples():
        name = f"{r.method}_{r.species}"
        sample = frame.loc[
            frame.parity_group == r.group, ["reference_" + r.species, name]
        ]
        x, y = sample.to_numpy().T
        group = mse[mse.parity_group == r.group]
        rmse = np.sqrt(group[name].mean())
        assert len(group) == r.n_conditions_per_configuration * r.n_configurations
        assert np.isfinite(sample).all().all() and len(sample) == r.raw_slow_points
        positive = (x > 0) & (y > 0)
        shown = (x >= 1) & (x <= 1200) & (y >= 1) & (y <= 1200)
        assert (x <= 0).sum() == r.truth_nonpositive and (
            y <= 0
        ).sum() == r.prediction_nonpositive
        assert (
            positive.sum() == r.positive_log_points
            and (~positive).sum() == r.log_excluded_union
        )
        assert (
            shown.sum() == r.main_shown_points
            and (positive & ~shown).sum() == r.positive_outside_main
        )
        np.testing.assert_allclose(
            [rmse, shown.mean()],
            [r.RMSE_all_raw_slow_points, r.main_shown_fraction_all_slow],
            rtol=1e-10,
        )
        rows.append(
            dict(
                panel=r.panel,
                group=r.group,
                species=r.species,
                method=r.method,
                n=len(x),
                shown=shown.sum(),
                rmse=rmse,
            )
        )
    pd.DataFrame(rows).to_csv(out / (path.name + "_parity.csv"), index=False)


def paired(source, mse, out):
    target = read(source / "Fig_S13/a_h_paired_RMSE.csv")
    rows = []
    for r in target.itertuples():
        table = mse[r.comparison]
        distance = table.distance_percent
        keep = (
            distance.isna()
            if pd.isna(r.distance_percent)
            else distance == r.distance_percent
        )
        matches = table[keep & (table.direction == r.group)]
        assert len(matches) == r.n_conditions
        teacher, student = [
            np.sqrt(matches[f"{m}_{r.species}"].mean()) for m in METHODS
        ]
        ratio = student / teacher
        np.testing.assert_allclose(
            [teacher, student, ratio],
            [r.teacher_RMSE, r.student_RMSE, r.student_to_teacher_ratio],
            rtol=1e-10,
        )
        assert (student < teacher) == r.student_lower
        rows.append(
            dict(
                panel=r.panel,
                comparison=r.comparison,
                group=r.group,
                distance=r.distance_percent,
                reference=r.reference,
                species=r.species,
                teacher=teacher,
                student=student,
                ratio=ratio,
            )
        )
    data = pd.DataFrame(rows)
    assert len(data) == 144
    test = data[(data.comparison == "initial_condition") & (data.reference == "test")]
    assert len(test) == 48 and (test.ratio < 1).sum() == 12
    data.to_csv(out / "Fig_S13_paired.csv", index=False)
    return data


def plot(data, out):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.5), layout="constrained")
    for row, comparison in enumerate(("initial_condition", "rate_mismatch")):
        for j, s in enumerate(SPECIES):
            ax = axes[row, j]
            selection = data[(data.species == s) & (data.comparison == comparison)]
            for group, points in selection.groupby("group"):
                ax.scatter(
                    points.teacher, points.student, label=group, s=25, alpha=0.82
                )
            lo, hi = np.array(
                [
                    selection[["teacher", "student"]].min().min() * 0.9,
                    selection[["teacher", "student"]].max().max() * 1.1,
                ]
            )
            ax.plot([lo, hi], [lo, hi], ls="--", color=".35", lw=1)
            ax.set(
                xscale="log",
                yscale="log",
                xlim=(lo, hi),
                ylim=(lo, hi),
                title="ES" if s == "C" else s,
            )
            # Use the same compact labels along both axes, including narrow ranges.
            candidates = np.outer(
                10.0 ** np.arange(-3, 4), [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8]
            ).ravel()
            ticks = []
            for v in candidates[(candidates >= lo) & (candidates <= hi)]:
                if not ticks or np.log(v / ticks[-1]) > 0.19 * np.log(hi / lo):
                    ticks.append(v)
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_ticks(ticks, labels=[f"{v:g}" for v in ticks])
                axis.set_minor_formatter(NullFormatter())
            if j == 0:
                ax.set_ylabel(
                    ["Initial conditions", "Rate mismatch"][row] + "\nStudent RMSE"
                )
            if row == 1:
                ax.set_xlabel("Teacher RMSE")
            if j == 3:
                ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    fig.savefig(out / "s13.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--checkpoints",
        action="store_true",
        help="Also re-evaluate the two original MM networks on CPU.",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = frames(args.data, args.checkpoints, args.out)
    summary = {name: scores(table) for name, table in raw.items()}
    for name, folder in [
        ("initial_condition", "Fig_S11"),
        ("rate_mismatch", "Fig_S12"),
    ]:
        parity(raw[name], summary[name], args.data / folder, args.out)
    plot(paired(args.data, summary, args.out), args.out)
    print(
        "S11–S13 verified. Student RMSE is lower in 12 of 48 nonzero initial-condition comparisons."
    )


if __name__ == "__main__":
    main()
