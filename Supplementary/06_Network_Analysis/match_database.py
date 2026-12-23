"""Match original MCF7 candidate edges against archived human OmniPath records."""
from collections import defaultdict
from itertools import product
import json

import numpy as np
import pandas as pd


def records(folder, kind, source, target):
    # One database row can match several readout pairs. Recover unique records
    # by snapshot line number before repeating the gene-level joins.
    path = folder / f"mcf7_candidate_network_{kind}_records.tsv"
    rows = pd.read_csv(path, sep="\t").drop_duplicates("db_line_including_header")
    lookup = defaultdict(list)
    for row in rows.itertuples():
        key = (getattr(row, f"db_{source}_genesymbol"), getattr(row, f"db_{target}_genesymbol"))
        lookup[key].append(row)
    return lookup


def match(genes, sites, interactions, modifications, source, target):
    direct, ptm = [], []
    for pair in product(genes[source], genes[target]):
        direct.extend(r for r in interactions[pair] if r.db_is_directed)
        ptm.extend(modifications[pair])
    consensus = [r for r in direct if r.db_consensus_direction]
    signor = [r for r in direct if "SIGNOR" in r.db_sources.split(";")]
    phospho = [r for r in ptm if r.db_modification == "phosphorylation"
               and (r.db_residue_type, r.db_residue_offset) in sites[target]]
    return {
        "directed_record_count": len(direct),
        "consensus_direction_record_count": len(consensus),
        "SIGNOR_exact_resource_record_count": len(signor),
        "SIGNOR_and_consensus_record_count": sum(r.db_consensus_direction for r in signor),
        "enzyme_substrate_gene_pair_record_count": len(ptm),
        "original_label_site_phosphorylation_record_count": len(phospho),
    }


def compare(data, out, genes):
    folder = data / "Tables" / "MCF7"
    truth = pd.read_csv(folder / "mcf7_candidate_network_database_matches.csv")
    truth = truth.set_index(["source", "target"], verify_integrity=True).sort_index()
    interactions = records(folder, "interaction", "source", "target")
    ptm = records(folder, "ptm", "enzyme", "substrate")
    sites = {}
    for row in truth.reset_index().itertuples():
        for side in ["source", "target"]:
            name = getattr(row, side)
            label = json.loads(getattr(row, side + "_original_label_sites"))
            values = {tuple(site) for site in label}
            assert sites.setdefault(name, values) == values
            assert genes[name] == set(json.loads(getattr(row, side + "_candidate_gene_set")))

    counts = []
    for a, b in truth.index:
        row = {}
        for direction, pair in (("forward", (a, b)), ("reverse", (b, a))):
            hits = match(genes, sites, interactions, ptm, *pair)
            row.update({f"{direction}_{k}": v for k, v in hits.items()})
        counts.append(row)
    counts = pd.DataFrame(counts, index=truth.index)
    np.testing.assert_array_equal(counts.values, truth[counts.columns].values)
    counts.to_csv(out / "database_record_counts.csv")

    totals, selected = [], {}
    for model in ("Teacher", "Student"):
        gates = pd.read_csv(data / "Fig_6" / f"a_{model.lower()}_gates.csv", index_col=0)
        assert gates.shape == (41, 41) and set(gates) == set(gates.index) == set(genes)
        edges = {(a, b) for a in gates.index for b in gates if a != b and gates.at[a, b] >= 0.5}
        selected[model] = edges
        shown = {e for e in edges if genes[e[0]].isdisjoint(genes[e[1]])}
        assert edges == set(truth.index[truth[f"{model}_in_raw_network"]])
        assert shown == set(truth.index[truth[f"{model}_in_cross_target_display"]])
        for scope, pairs in (("raw", edges), ("cross_target", shown)):
            # One readout pair contributes at most once per category.
            hits = counts.loc[sorted(pairs)].gt(0).sum()
            totals.append(dict(model=model, scope=scope, edges=len(pairs),
                               **{k.removesuffix("_record_count"): int(v) for k, v in hits.items()}))
    assert set.union(*selected.values()) == set(truth.index)
    assert len(set.intersection(*selected.values())) == 141
    totals = pd.DataFrame(totals)
    totals.to_csv(out / "database_edge_coverage.csv", index=False)
    return selected, totals
