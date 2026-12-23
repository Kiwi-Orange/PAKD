"""Render the MCF7 gate matrices and candidate networks from Fig_6 in Source Data.

Run from the repository root:
    python HPN-DREAM/make_candidate_networks.py --data Source_Data --out results/fig6

The input contains the two fitted Hill networks and archived plotting metadata.
Each node is an antibody readout. The labels describe fitted response forms and
do not establish causal signs. The exclusion of overlapping targets only affects
panel b. Network positions, colors, gate order and line styles follow the
Source Data. Label wrapping and edge routing are adjusted for legibility.

Experimental source: HPN-DREAM Breast Cancer Network Inference Challenge,
MCF7 (Hill et al., Nature Methods 13, 310–318, 2016), Synapse syn1720047.
https://www.synapse.org/#!Synapse:syn1720047
See Fig_6/README.md for annotation provenance and reuse information.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np
import pandas as pd

STYLES = {
    "activation": ("#1B9E77", "solid"),
    "inhibition": ("#7B3294", (0, (3.5, 1.8))),
}
MODELS = ("teacher", "student")


def read_fit(folder, model):
    """Cross-check the selected edges, display filter and weights against the gates."""
    nodes = pd.read_csv(folder / "ab_readouts.csv", keep_default_na=False)
    nodes = (
        nodes.loc[nodes.model == model].sort_values("matrix_index").set_index("readout")
    )
    gates = pd.read_csv(folder / f"a_{model}_gates.csv", index_col=0)
    edges = pd.read_csv(folder / "ab_selected_edges.csv", keep_default_na=False)
    edges = edges.loc[edges.model == model].copy()
    np.testing.assert_array_equal(nodes.matrix_index, np.arange(1, 42))
    assert (
        nodes.index.is_unique
        and nodes.index.equals(gates.columns)
        and nodes.index.equals(gates.index)
    )
    matrix = gates.to_numpy()
    assert np.all((matrix >= 0) & (matrix <= 1)) and np.all(matrix.diagonal() == 0)
    i, j = np.where(matrix >= 0.5)
    selected = set(zip(nodes.index[i], nodes.index[j]))
    assert (
        len(edges) == len(selected)
        and set(zip(edges.source_readout, edges.target_readout)) == selected
    )
    # The independently exported gate matrix has slightly lower precision.
    np.testing.assert_allclose(
        [gates.at[r.source_readout, r.target_readout] for r in edges.itertuples()],
        edges.gate,
        rtol=0,
        atol=1e-7,
    )
    genes = {readout: set(s.split("|")) for readout, s in nodes.target_genes.items()}
    for r in edges.itertuples():
        shared = genes[r.source_readout] & genes[r.target_readout]
        assert ("|".join(sorted(shared)) or "None") == r.shared_target_genes
        assert r.shown_in_b == int(not shared)

    # Normalize before applying the display-only overlap filter.
    weight = edges.mean_beta_per_min.abs() + 0.1 * edges.gate
    u = (weight - weight.min()) / (weight.max() - weight.min())
    np.testing.assert_allclose(edges.plot_weight, weight)
    np.testing.assert_allclose(edges.weight_scaled, u, atol=1e-12)
    np.testing.assert_allclose(
        edges.line_width_pt, edges.shown_in_b * (0.4 + 1.6 * u**0.7)
    )
    np.testing.assert_allclose(edges.opacity, edges.shown_in_b * (0.3 + 0.5 * u))
    shown = edges.loc[edges.shown_in_b == 1].sort_values("plot_weight")
    forms = shown.hill_form.value_counts()
    assert set(forms.index) == set(STYLES)
    counts = dict(
        model=model,
        a_selected=len(edges),
        excluded_target_overlap=len(edges) - len(shown),
        b_shown=len(shown),
        **{f"b_{name}_form": int(forms[name]) for name in STYLES},
    )
    return nodes, matrix, shown, counts, selected


def heatmap(ax, nodes, matrix, counts):
    image = ax.imshow(
        matrix, cmap="YlOrRd", vmin=0, vmax=1, interpolation="nearest", aspect="equal"
    )
    ticks = np.arange(len(nodes))
    ax.set_xticks(ticks, labels=nodes.matrix_label, rotation=90, fontsize=7)
    ax.set_yticks(ticks, labels=nodes.matrix_label, fontsize=7)
    ax.tick_params(length=1.6, pad=2, width=0.6)
    ax.set(xlabel="Target readout", ylabel="Source readout")
    for _, group in nodes.groupby("pathway", sort=False):
        start = group.matrix_index.min() - 1.5
        ax.add_patch(
            Rectangle(
                (start, start),
                len(group),
                len(group),
                fill=False,
                edgecolor=group.node_color.iloc[0],
                lw=1.4,
                clip_on=False,
                zorder=3,
            )
        )
    ax.set_title(
        f"{counts['model'].title()} · {counts['a_selected']} selected edges",
        pad=10,
        weight="bold",
    )
    return image


def network(ax, nodes, edges, counts):
    ax.set(xlim=(-3.16, 3.16), ylim=(-3.18, 3.18))
    ax.axis("off")
    labels = {}
    for r in nodes.itertuples():
        text = r.network_label.replace("/ ", "/\n").replace("α/β p", "α/β\np")
        labels[r.Index] = ax.text(
            r.x,
            r.y,
            text,
            ha="center",
            va="center",
            color="white",
            size=8,
            fontweight="bold",
            zorder=4,
            linespacing=1.05,
            bbox=dict(boxstyle="round,pad=.34", fc=r.node_color, ec="white", lw=0.9),
        )
    # Clip arrow endpoints against the text boxes instead of assuming one node radius.
    ax.figure.canvas.draw()
    for r in edges.itertuples():
        a, b = labels[r.source_readout], labels[r.target_readout]
        color, ls = STYLES[r.hill_form]
        curve = 0.30 if a.get_position()[1] == b.get_position()[1] else 0.32
        arrow = FancyArrowPatch(
            a.get_position(),
            b.get_position(),
            patchA=a.get_bbox_patch(),
            patchB=b.get_bbox_patch(),
            shrinkA=0.8,
            shrinkB=1.4,
            arrowstyle="->" if r.hill_form == "activation" else "-|>",
            connectionstyle=f"arc3,rad={curve}",
            mutation_scale=10,
            color=color,
            linewidth=r.line_width_pt,
            linestyle=ls,
            alpha=r.opacity,
            zorder=1,
        )
        ax.add_patch(arrow)
    ax.set_title(
        f"{counts['model'].title()} · {len(edges)} displayed edges", weight="bold"
    )
    handles = [
        Line2D(
            [],
            [],
            lw=2.2,
            color=color,
            ls=style,
            label=f"{name.title()} form ({counts[f'b_{name}_form']})",
        )
        for name, (color, style) in STYLES.items()
    ]
    ax.legend(
        handles=handles,
        ncol=2,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.006),
        fontsize=10,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--data", type=Path, required=True, help="Extracted Source_Data directory"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folder = args.data / "Fig_6"
    fits = [read_fit(folder, m) for m in MODELS]
    counts = pd.DataFrame([fit[3] for fit in fits])
    pd.testing.assert_frame_equal(counts, pd.read_csv(folder / "ab_counts.csv"))
    shared = fits[0][4] & fits[1][4]
    assert len(shared) == 141
    args.out.mkdir(exist_ok=True, parents=True)
    counts.to_csv(args.out / "Fig_6_counts.csv", index=False)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
        }
    )
    fig = plt.figure(figsize=(16, 18))
    fig.text(0.022, 0.975, "a   Topology gates", weight="bold", size=17)
    fig.text(0.022, 0.476, "b   Candidate regulatory networks", weight="bold", size=17)
    for j, (nodes, matrix, edges, summary, _) in enumerate(fits):
        image = heatmap(
            fig.add_axes([0.09 + j * 0.47, 0.585, 0.39, 0.39 * 16 / 18]),
            nodes,
            matrix,
            summary,
        )
        network(
            fig.add_axes([0.006 + j * 0.514, 0.038, 0.474, 0.405]),
            nodes,
            edges,
            summary,
        )
    bar = fig.colorbar(image, cax=fig.add_axes([0.965, 0.665, 0.009, 0.19]))
    bar.ax.tick_params(labelsize=9)
    bar.ax.set_title("Gate", fontsize=10, pad=8)
    nodes = fits[0][0]
    legend = [
        Patch(facecolor=r.node_color, label=r.pathway)
        for r in nodes.drop_duplicates("pathway").itertuples()
    ]
    fig.legend(
        handles=legend,
        ncol=len(legend),
        frameon=False,
        loc="center",
        bbox_to_anchor=(0.5, 0.512),
        fontsize=11,
    )
    for name, group in nodes.groupby("layer", sort=False):
        y = group.y.mean()
        fig.text(
            0.5,
            0.038 + 0.405 * (y + 3.18) / 6.36,
            name.replace(" ", "\n", 1),
            va="center",
            ha="center",
            fontsize=8.5,
            color="#475569",
        )
    fig.text(
        0.5,
        0.018,
        "MCF7 · HPN-DREAM Breast Cancer Network Inference Challenge · Hill et al. (2016) · Synapse syn1720047",
        ha="center",
        size=10,
        color="#475569",
    )
    for ext in ("pdf", "png"):
        fig.savefig(
            args.out / f"Fig_6.{ext}", dpi=180, facecolor="white", bbox_inches="tight"
        )
    plt.close(fig)
    print(counts.to_string(index=False))
    print(f"Shared selected readout pairs before filtering: {len(shared)}")


if __name__ == "__main__":
    main()
