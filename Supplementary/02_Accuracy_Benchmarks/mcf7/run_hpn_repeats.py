"""Regenerate the MCF7 accuracy rows in Table 2 with independent training seeds."""
from argparse import ArgumentParser
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
import torch

from pipeline import HPN, train_pair

SEEDS = (42, 142, 242)


def inputs(midas):
    df = pd.read_csv(midas)
    predictors = [c for c in df if c.startswith(("TR:", "DA:"))]
    readouts = [c for c in df if c.startswith("DV:")]
    x = df[predictors].to_numpy(np.float32)
    y = df[readouts].to_numpy(float)
    # Lexicographic vector order reproduces the original Teacher query grid.
    vectors = np.unique(x[:, :-1], axis=0).astype(int)
    if x.shape != (312, 13) or y.shape != (312, 41) or vectors.shape != (36, 12):
        raise ValueError("Expected the original 312-row MCF7 main design")
    if not np.isfinite(y).all() or (y.std(0) <= 0).any() or (x[:, -1] >= 60).sum() != 120:
        raise ValueError("Check the MCF7 observations and time units")
    labels = []
    for vector in vectors:
        selected = [c for c, flag in zip(predictors, vector) if flag]
        terms = [next((c.split(":")[1] for c in selected if c.endswith(group)), "None")
                 for group in (":Stimuli", ":Inhibitors")]
        labels.append("_".join(terms))
    return x, y, [c[3:] for c in readouts], vectors, labels


def evaluate(x, y, predictions, seed):
    rows = []
    for method, values in predictions.items():
        error = values.astype(float) - y
        if not np.isfinite(error).all():
            raise ValueError("A fitted model returned nonfinite predictions")
        row = dict(case="HPNDREAM", seed=seed, method=method, reference_type="observed_training_data_fit")
        for window, mask in (("macro", x[:, -1] >= 60), ("full", slice(None))):
            row[window + "_rmse"] = np.sqrt(np.mean(error[mask] ** 2))
            row[window + "_nrmse"] = np.sqrt(np.mean((error[mask] / y.std(0)) ** 2))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--midas", type=Path, default=HPN / "experimental/MIDAS/MD_MCF7_main.csv")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Default runs all three seeds")
    parser.add_argument("--quick", action="store_true", help="One epoch per neural model")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = inputs(args.midas)
    x, y = data[:2]
    root = args.out / "smoke" if args.quick else args.out
    rows = []
    for seed in [args.seed] if args.seed is not None else SEEDS:
        folder = root / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=False)
        predictions = train_pair(*data, seed, args.quick, folder)
        np.savez_compressed(folder / "predictions.npz", **predictions)
        result = evaluate(x, y, predictions, seed)
        result.to_csv(folder / "metrics.csv", index=False)
        print(result.to_string(index=False), flush=True)
        rows.append(result)
    if len(rows) == len(SEEDS):
        all_rows = pd.concat(rows, ignore_index=True)
        all_rows.to_csv(root / "metrics.csv", index=False)
        columns = ["macro_rmse", "full_rmse", "macro_nrmse", "full_nrmse"]
        summary = all_rows.groupby("method")[columns].agg(["mean", "std"])
        summary.columns = ["_".join(c) for c in summary.columns]
        summary.to_csv(root / "summary.csv")
        print(summary.to_string())


if __name__ == "__main__":
    main()
