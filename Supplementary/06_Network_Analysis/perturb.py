"""Integrate the conditional Hill fit for EGF without inhibitor (Fig. S14a,b)."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from itertools import product, islice
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp


def load_parameters():
    here = Path(__file__).resolve().parent / "conditional_egf"
    nodes = pd.read_csv(here / "nodes.csv", float_precision="round_trip").set_index("readout")
    edges = pd.read_csv(here / "edges.csv", float_precision="round_trip")
    source = nodes.index.get_indexer(edges.source)
    target = nodes.index.get_indexer(edges.target)
    assert len(nodes) == 41 and len(edges) == 256
    assert (source >= 0).all() and (target >= 0).all() and (source != target).all()
    parameters = {}
    for field in ["K", "n", "a", "forms"]:
        matrix = np.zeros((len(nodes), len(nodes)))
        matrix[source, target] = edges[field]
        parameters[field] = matrix
    for field in nodes.columns:
        parameters[field] = nodes[field].to_numpy()
    parameters["names"] = nodes.index.to_numpy()
    return parameters, list(zip(source, target))


def integrate(p):
    eps = 1e-12
    n = np.clip(p["n"], 0.1, 6.0)
    kn = p["K"] ** n

    def rhs(t, x):
        xn = (np.maximum(x, 0)[:, None] + eps) ** n
        denom = kn + xn + eps
        hill = (p["forms"] * np.clip(xn / denom, 0, 1)
                + (1 - p["forms"]) * np.clip(kn / denom, 0, 1))
        return np.clip(-p["gamma"] * x + p["basal"] + (p["a"] * hill).sum(axis=0), -100, 100)

    # The six distinct measurement times for EGF_None, in minutes.
    result = solve_ivp(rhs, (0, 240), p["initial"], t_eval=[5, 15, 30, 60, 120, 240],
                       method="LSODA", rtol=1e-9, atol=1e-11)
    if not result.success or not np.isfinite(result.y).all():
        raise RuntimeError(result.message)
    return result.y.T


def evaluate(task):
    p, reference, (src, dst), key, change = task
    p = p.copy()
    p[key] = p[key].copy()
    base = p[key][src, dst]
    if key == "n":
        base = np.clip(base, 0.1, 6)
    requested = base * (1 + change)
    actual = np.clip(requested, 0.1, 6) if key == "n" else requested
    p[key][src, dst] = actual
    displacement = (integrate(p) - reference) * p["scale_over_noise_sd"]
    return dict(source=p["names"][src], target=p["names"][dst], parameter=key,
                relative_delta=change, requested_value=requested, applied_value=actual,
                noise_standardized_RMS_prediction_displacement=np.sqrt(np.mean(displacement**2)))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=1, type=int)
    parser.add_argument("--limit", type=int, help="Run just the first N perturbations for a quick test")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 3072:
        parser.error("--limit must be between 1 and 3072")
    p, pairs = load_parameters()
    reference = integrate(p)
    tasks = product([p], [reference], pairs, ["K", "n", "a"], [-0.2, -0.1, 0.1, 0.2])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = pd.DataFrame(pool.map(evaluate, islice(tasks, args.limit), chunksize=8))
    args.out.mkdir(parents=True, exist_ok=True)
    name = "perturbations" if len(result) == 3072 else "partial_perturbations"
    result.to_csv(args.out / f"{name}.csv", index=False)
    print(f"Integrated {len(result)} perturbations")
    if len(result) == 3072:
        maxima = result.groupby(["source", "target"])[result.columns[-1]].max()
        print(f"Edges exceeding 0.1 working-noise SD: {(maxima > 0.1).sum()} / {len(maxima)}")


if __name__ == "__main__":
    main()
