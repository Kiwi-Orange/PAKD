"""Refit paired MCF7 surrogates and their additive Hill networks."""
from argparse import ArgumentParser
from dataclasses import asdict
from itertools import permutations
import json
from pathlib import Path
import random
import os

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
import torch

from resample import fit_surrogates, HPN, SEED
import darts_hill_discovery as hill


def fit_hill(times, raw, names, conditions, device, quick, out):
    """Use the original phase optimizer with separate stage devices."""
    cfg = hill.TrainConfig(lr=.001, lambda_sparse=1e-5, lambda_beta=0., gate_temp_start=2.,
                           gate_temp_end=.4, clip_grad=2., phase1_epochs=1 if quick else 3000,
                           phase2_epochs=1 if quick else 500, ode_method="dopri5", ode_atol=.001,
                           ode_rtol=.05, early_stop_patience=100, early_stop_min_delta=1e-6,
                           gate_thr=.5, time_weight_alpha=0., time_weight_min=.3)
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    order = np.argsort(names)
    groups = np.argsort(conditions)
    names, conditions = names[order], conditions[groups]
    values = raw.astype(np.float64)[groups][:, :, order]
    if values.shape != (36, 97, 41) or not np.isfinite(values).all():
        raise ValueError("Expected finite predictions for 36 conditions, 97 times and 41 readouts")
    norm, mins, scales = map(np.stack, zip(*(hill.normalize_proteins(v) for v in values)))
    x = torch.tensor(norm, dtype=torch.float32)
    t = torch.tensor(times, dtype=torch.float32)
    derivatives = torch.tensor(np.stack([hill.compute_spline_derivatives(t.numpy(), v.numpy())
                                         for v in x]), device=device)
    shared = hill.SharedTopology(41, init_gate_bias=-2., gate_temperature=2.).to(device)
    models = [hill.ConditionODE(shared, use_additive=True, use_multiplicative=False).to(device)
              for _ in conditions]
    td, xd = t.to(device), x.to(device)

    # The archived time_weight_alpha=0 assigns unit temporal weights.
    def derivative_error():
        return sum((cm(td, v) - dy).square().mean()
                   for cm, v, dy in zip(models, xd, derivatives)) / len(models)

    epochs = cfg.phase1_epochs + cfg.phase2_epochs
    hill._run_phase_multi(shared, models, derivative_error, cfg, cfg.phase1_epochs,
                          0, epochs, "Derivative matching")
    # The original optimizer restores the best parameters but keeps the
    # terminal temperature. A new optimizer is used for trajectory fitting.
    for model in models:
        model.cpu()

    def simulate(cm, v):
        return hill.torchode_solve(cm, v[0], t, method=cfg.ode_method,
                                   atol=cfg.ode_atol, rtol=cfg.ode_rtol)

    def trajectory_error():
        return sum((simulate(cm, v) - v).square().mean() for cm, v in zip(models, x)) / len(models)

    hill._run_phase_multi(shared, models, trajectory_error, cfg, cfg.phase2_epochs,
                          cfg.phase1_epochs, epochs, "Trajectory matching")
    with torch.no_grad():
        params = hill.export_shared_model(shared, models, conditions)
        fitted = torch.stack([simulate(cm, v) for cm, v in zip(models, x)])
        if fitted.shape != x.shape or not torch.isfinite(fitted).all():
            raise ValueError("Incomplete post-fit integration")
        rmse = (fitted - x).square().mean().sqrt().item()
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "hill.npz", names=names, conditions=conditions, mins=mins,
                        scales=scales, times=times, **params)
    gates = pd.DataFrame(params["gates"], index=names, columns=names)
    gates.to_csv(out / "gates.csv", index_label="source")
    config = {"phase1": device, "phase2": "cpu", "seed": SEED, "training": asdict(cfg),
              "postfit_normalized_RMSE": rmse, "selected": int((gates >= .5).values.sum())}
    (out / "fit.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")


def aggregate(out):
    from verify import stability

    tables, results = [], []
    for model in ["Teacher", "Student"]:
        frame = pd.DataFrame()
        for i in range(1, 51):
            path = out / f"fit_{i:03d}" / model / "gates.csv"
            gates = pd.read_csv(path, index_col=0)
            if not np.isfinite(gates.values).all() or not gates.index.equals(gates.columns):
                raise ValueError(f"Invalid gate matrix in {path}")
            if frame.empty:
                frame = pd.DataFrame(list(permutations(gates.index, 2)), columns=["source", "target"])
                frame.insert(0, "model", model)
            frame[f"fit_{i:03d}"] = [int(gates.at[row.source, row.target] >= .5)
                                     for row in frame.itertuples()]
        tables.append(frame)
        sizes, adjusted, pairs = stability(frame.iloc[:, 3:].to_numpy(dtype=np.int64))
        results.append(dict(model=model, mean_edges=sizes.mean(),
                            mean_jaccard=pairs.jaccard.mean(), nogueira=adjusted))
    pd.concat(tables).to_csv(out / "binary_selections.csv", index=False)
    pd.DataFrame(results).to_csv(out / "refit_stability.csv", index=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--midas", type=Path, default=HPN / "experimental/MIDAS/MD_MCF7_main.csv")
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu",
                        help="Device for derivative matching only. The study used mps.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--fit", type=int, choices=range(1, 51), metavar="1..50")
    group.add_argument("--aggregate", action="store_true", help="Combine all 50 complete fit folders")
    parser.add_argument("--quick", action="store_true", help="One epoch per stage for a smoke test")
    args = parser.parse_args()
    if args.aggregate:
        if args.quick:
            parser.error("Smoke-test fits cannot be pooled")
        aggregate(args.out)
        return
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("The selected first stage requires Apple MPS")
    torch.set_num_threads(1)
    name = "smoke" if args.quick else "fit"
    folder = args.out / f"{name}_{args.fit:03d}"
    folder.mkdir(parents=True, exist_ok=False)
    fit_surrogates(args.midas, args.fit, args.quick, folder)
    torch.use_deterministic_algorithms(False)
    with np.load(folder / "dense_predictions.npz", allow_pickle=False) as dense:
        for model in ("Teacher", "Student"):
            fit_hill(dense["time_points"], dense[f"{model.lower()}_dense_clipped"],
                     dense["protein_names"], dense["condition_names"],
                     args.device, args.quick, folder / model)


if __name__ == "__main__":
    main()
