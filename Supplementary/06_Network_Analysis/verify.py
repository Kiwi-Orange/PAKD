"""Recompute MCF7 sensitivity, consistency and coverage from the unpacked Source Data."""
from argparse import ArgumentParser
from itertools import permutations, product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from match_database import compare

PAIR = ["source", "target"]
SCORE = "noise_standardized_RMS_prediction_displacement"
MODELS = ["Teacher", "Student"]
COLORS = ["#1976ac", "#c7363c"]


def sensitivity(folder, edges, out, recomputed=None):
    rows = pd.read_csv(folder / "a_b_perturbations.csv")
    assert rows.success.all() and rows.condition.eq("EGF_None").all()
    keys = PAIR + ["parameter", "relative_delta"]
    rows = rows.set_index(keys, verify_integrity=True).sort_index()
    expected = {(*e, p, delta) for e, p, delta in product(edges, "Kna", [-.2, -.1, .1, .2])}
    assert set(rows.index) == expected and np.isfinite(rows[SCORE]).all()
    if recomputed is not None:
        run = pd.read_csv(recomputed).set_index(keys, verify_integrity=True).sort_index()
        assert run.index.equals(rows.index)
        np.testing.assert_allclose(run.applied_value, rows.applied_value, atol=1e-12)
        error = (run[SCORE] - rows[SCORE]).abs()
        print(f"Maximum absolute change in integrated displacement score: {error.max():.6g}")
        np.testing.assert_allclose(run[SCORE], rows[SCORE], atol=1e-5, rtol=1e-4)
        rows = run
    scores = rows[SCORE].groupby(level=keys[:3]).max().unstack()
    scores["score"] = scores.max(axis=1)
    stored = pd.read_csv(folder / "a_b_edge_scores.csv").set_index(PAIR).sort_index()
    assert stored.index.equals(scores.index)
    for field in "Kna":
        np.testing.assert_allclose(scores[field], stored[field + "_max_score"], atol=1e-5, rtol=1e-4)
    np.testing.assert_allclose(scores.score, stored.score, atol=1e-5, rtol=1e-4)
    scores = scores.sort_values("score", ascending=False)
    scores.to_csv(out / "sensitivity.csv")
    assert (scores.score > 0.1).sum() == 187

    scans = pd.read_csv(folder / "c_h_scans.csv")
    scans = scans.set_index(PAIR + ["field"])
    base = scans.loc[scans.requested_factor.eq(1), "refitted_target_MSE"]
    assert len(scans) == 168 and len(base) == 18 and base.index.is_unique and (base > 0).all()
    for kind in ["fixed_other", "refitted"]:
        ratio = scans[kind + "_target_MSE"] / base.reindex(scans.index)
        np.testing.assert_allclose(ratio, scans[kind + "_ratio"], rtol=1e-8)
        scans[kind + "_ratio"] = ratio
    scans[["effective_factor", "fixed_other_ratio", "refitted_ratio"]].to_csv(out / "scan_ratios.csv")
    return scores


def stability(x):
    """Rows are distinct candidate edges, columns are matched fits."""
    sizes = x.sum(axis=0)
    density = x.mean()
    if not 0 < density < 1:
        raise ValueError("Chance variance is zero for this selection matrix")
    adjusted = 1 - x.var(axis=1, ddof=1).mean() / (density * (1 - density))
    intersection = x.T @ x
    union = sizes[:, None] + sizes[None, :] - intersection
    i, j = np.triu_indices(x.shape[1], 1)
    if (union[i, j] == 0).any():
        raise ValueError("Jaccard overlap is undefined for two empty graphs")
    pairs = pd.DataFrame(dict(fit_i=i+1, fit_j=j+1, intersection=intersection[i, j],
                              union=union[i, j], jaccard=intersection[i, j] / union[i, j]))
    return sizes, adjusted, pairs


def selections(data, genes, out):
    folder = data / "Fig_S15"
    binary = pd.read_csv(folder / "abcd_binary_selections.csv")
    quality = pd.read_csv(folder / "a_fit_quality.csv")
    freqs = pd.read_csv(folder / "b_ranked_frequencies.csv")
    recorded = pd.read_csv(folder / "c_pairwise_jaccard.csv")
    stats = pd.read_csv(folder / "d_adjusted_stability.csv").set_index("model")
    core = pd.read_csv(data / "Fig_S16" / "ab_core_edges.csv")
    candidates = set(permutations(genes, 2))
    cols = [f"fit_{i:03d}" for i in range(1, 51)]
    assert set(binary.model) == set(MODELS)
    summaries, overlaps, cores = [], [], {}
    counts = pd.DataFrame(index=pd.MultiIndex.from_tuples(sorted(candidates), names=PAIR))
    counts["cross_target"] = [genes[a].isdisjoint(genes[b]) for a, b in counts.index]
    for model in MODELS:
        block = binary[binary.model.eq(model)].set_index(PAIR, verify_integrity=True).sort_index()
        assert block.index.equals(counts.index) and block[cols].isin([0, 1]).all().all()
        x = block[cols].to_numpy(dtype=np.int64)
        sizes, adjusted, pairs = stability(x)
        check = quality[quality.model.eq(model)].sort_values("fit_id")
        np.testing.assert_array_equal(check.fit_id, np.arange(1, 51))
        np.testing.assert_array_equal(sizes, check.selected_edges)
        reference = recorded[recorded.model.eq(model)].sort_values(["fit_i", "fit_j"])
        np.testing.assert_allclose(pairs.values, reference[pairs.columns].values)
        np.testing.assert_allclose(adjusted, stats.at[model, "nogueira_stability"])
        np.testing.assert_allclose(pairs.jaccard.mean(), stats.at[model, "mean_jaccard"])
        overlaps.append(pairs.assign(model=model))

        counts[model] = x.sum(axis=1)
        ranks = freqs[freqs.model.eq(model)].set_index(PAIR).sort_index()
        assert ranks.index.equals(counts.index)
        np.testing.assert_array_equal(counts[model], ranks.selection_count)
        np.testing.assert_allclose(counts[model] / 50, ranks.frequency)
        np.testing.assert_array_equal(counts.cross_target, ranks.cross_target)
        keep = counts.cross_target & counts[model].ge(40)
        cores[model] = set(counts.index[keep])
        reported = core[core.model.eq(model)].set_index(PAIR, verify_integrity=True).sort_index()
        assert reported.index.equals(counts.index[keep])
        np.testing.assert_array_equal(reported.selection_count, counts.loc[keep, model])
        q1, median, q3 = np.quantile(sizes, [0.25, 0.5, 0.75])
        summaries.append(dict(model=model, mean_edges=sizes.mean(), q1=q1, median=median, q3=q3,
                              mean_jaccard=pairs.jaccard.mean(), nogueira=adjusted, core=keep.sum()))
    assert len(set.intersection(*cores.values())) == 23
    assert len(set.union(*cores.values())) == 82
    counts.to_csv(out / "selection_counts.csv")
    counts.loc[sorted(set.union(*cores.values()))].to_csv(out / "cross_target_cores.csv")
    pd.concat(overlaps).to_csv(out / "pairwise_jaccard.csv", index=False)
    result = pd.DataFrame(summaries).set_index("model")
    result.to_csv(out / "stability.csv")
    return counts, result


def plot(scores, counts, summary, out):
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    ax[0].plot(np.arange(1, len(scores)+1), scores.score, color=COLORS[1], lw=2)
    ax[0].axhline(0.1, color="0.35", ls="--")
    ax[0].set(title="EGF sensitivity", xlabel="Student edge rank", ylabel="Peak displacement (noise SD)")
    ax[1].axhline(.8, color="0.35", ls="--", label="40 of 50 fits")
    for model, color in zip(MODELS, COLORS):
        f = counts[model].sort_values(ascending=False).to_numpy() / 50
        ax[1].semilogx(np.arange(1, len(f)+1), f, color=color, label=model, lw=2)
    ax[1].set(title="All directed pairs", xlabel="Edge rank", ylabel="Selection frequency")
    ax[1].legend(frameon=False, loc="lower left")
    for i, (model, color) in enumerate(zip(MODELS, COLORS)):
        values = summary.loc[model, ["mean_jaccard", "nogueira"]].values
        ax[2].bar(np.arange(2) + (i - .5) * .35, values, .35, color=color, label=model)
    ax[2].set_xticks([0, 1], ["Mean Jaccard", "Nogueira"])
    ax[2].set(title="Selection consistency", ylabel="Score")
    ax[2].legend(frameon=False, loc="upper left")
    ax[2].set_ylim(0, .5)
    for panel in ax:
        panel.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "network_diagnostics.png", dpi=180)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--perturbations", type=Path, help="Optional complete table from perturb.py")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python without -O to enable archive checks")
    data, out = args.data, args.out
    out.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(data / "Fig_S16" / "ab_readouts.csv").set_index("readout")
    genes = {name: set(g.split("|")) for name, g in labels.target_genes.items()}
    selected, coverage = compare(data, out, genes)
    scores = sensitivity(data / "Fig_S14", selected["Student"], out, args.perturbations)
    counts, summary = selections(data, genes, out)
    plot(scores, counts, summary, out)
    print(coverage[["model", "scope", "edges", "forward_directed", "reverse_directed"]].to_string(index=False))
    print(f"Influential Student edges: {(scores.score > .1).sum()} / {len(scores)}")
    print(summary.to_string())


if __name__ == "__main__":
    main()
