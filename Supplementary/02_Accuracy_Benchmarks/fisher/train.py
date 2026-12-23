"""Fisher–KPP, Table 2. Refit teacher, HMM and student on CPU."""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
import warnings

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.sparse import diags
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ORIGINAL = Path(__file__).resolve().parents[3] / "Fisher–KPP"
sys.path.insert(0, str(ORIGINAL))
from models import ResidualMLP  # noqa: E402
from train_teacher_multi import (
    MultiConditionReactionDataset,
    train_epoch as train_teacher_epoch,
)  # noqa: E402
from PAKD import (
    PAKDDataset,
    PAKDLoss,
    estimate_phase_timescales,
    train_epoch as train_student_epoch,
)  # noqa: E402
from HMM_clustering import FisherKPPHMMClustering  # noqa: E402

SEEDS = (42, 142, 242)
DATA_NAME = "data/fisher_kpp/teacher_fisher_kpp_eps0.01_n100_ics1.npy"
SOURCES = (
    "models.py",
    "train_teacher_multi.py",
    "PAKD.py",
    "HMM_clustering.py",
    "teacher_generation.py",
    "Fisher_KPP_simulation.py",
    "make_nature_figure.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def rng_hash() -> str:
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()


def state_hash(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def seed_all(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def prep() -> dict:
    """Freeze protocol once, before looking at new model errors."""
    protocol_path = HERE / "protocol.json"
    if protocol_path.exists():
        return json.loads(protocol_path.read_text())
    source_hashes = {name: sha(ORIGINAL / name) for name in SOURCES}
    data = np.load(ORIGINAL / DATA_NAME)
    assert data.shape == (1000, 201)
    assert np.unique(data[:, 1:101], axis=0).shape == (1, 100)
    assert data[0, 0] == 0 and data[-1, 0] == 10
    protocol = {
        "case": "FisherKPP",
        "seeds": list(SEEDS),
        "created_at_local": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "source": ORIGINAL.name,
        "source_sha256": source_hashes,
        "data_source": DATA_NAME,
        "data_sha256": sha(ORIGINAL / DATA_NAME),
        "data_shape": list(data.shape),
        "runner_sha256": sha(Path(__file__)),
        "teacher": {
            "architecture": "ResidualMLP",
            "input": 101,
            "output": 100,
            "width": 128,
            "blocks": 3,
            "epochs": TEACHER_EPOCHS,
            "batch": 64,
            "lr": 0.001,
            "optimizer": "Adam",
            "weight_decay": 1e-5,
            "scheduler": {"type": "ReduceLROnPlateau", "factor": 0.5, "patience": 50},
            "grad_clip_norm": 1,
            "checkpoint": "minimum epoch-average training MSE; no evaluation-error selection",
            "dropout": 0.0,
            "early_stop": "disabled",
        },
        "dense": {
            "samples": 5000,
            "times": "0 plus 4999 log-spaced points 1e-4..10",
            "clip": [0, 1],
            "time_feature": "log10(t+1), applied once",
        },
        "hmm": {
            "components": 2,
            "key_points": 50,
            "covariance_type": "diag",
            "n_iter": 100,
            "tol": 1e-4,
            "initialization": "original GMM + sticky initialization with original hmmlearn init_params behavior retained",
            "random_state": "same independent pipeline seed",
            "no_failure_fallback": True,
        },
        "student": {
            "architecture": "ResidualMLP",
            "input": 101,
            "output": 100,
            "width": 128,
            "blocks": 1,
            "epochs": STUDENT_EPOCHS,
            "batch": 64,
            "lr": 0.01,
            "optimizer": "Adam",
            "weight_decay": 1e-5,
            "scheduler": {"type": "ReduceLROnPlateau", "factor": 0.5, "patience": 20},
            "grad_clip_norm": "student parameters only, original behavior",
            "dropout": 0,
            "checkpoint": "final epoch, no evaluation-error selection",
            "hidden_layer": "last",
            "output_weight": 0.7,
            "hidden_weight": 0.3,
            "slow_phase_emphasis": 7,
            "weight_power": 7,
            "smoothness_weight": 0.01,
            "transition_sensitivity": 1,
            "samples": 4999,
            "implementation_note": "Original entropy-weighted L2 norm of output differences across shuffled batch, no division by dt and no square. This is original-code replication, not a literal paper equation implementation.",
        },
        "execution": {
            "device": "CPU",
            "dtype": "float32 training, float64 reference",
            "threads": 1,
            "num_workers": 0,
            "seed_policy": "reset numpy/torch to each pipeline seed before Teacher and Student; HMM receives same seed",
            "original_seed_note": "original Teacher hardcodes 42; original Student does not set seed. New repeats explicitly set all seeds.",
        },
        "evaluation": {
            "time_min": 1e-4,
            "time_max": 10,
            "nodes": 1001,
            "grid": "independent equal log-time bin midpoints; all 100 interior spatial nodes",
            "macro_cutoff_seconds": 0.21,
            "sensitivity_cutoffs_seconds": [0.1, 1],
            "cutoff_note": "0.21 s is the previously reported original-paper boundary, fixed across seeds; not an independently established physical slow boundary",
            "normalization": "carrying capacity 1, hence NRMSE equals physical RMSE",
            "primary_predictions": "raw, unclipped",
            "secondary_predictions": "original figure clip [0,1.05]",
            "temporal_weighting": "equal log-time nodes",
            "scope": "same single training initial condition, unobserved evaluation times; no claim of unseen-initial-condition generalization",
            "reference": "same n=100 method-of-lines system; high-precision Radau and BDF agreement; no spatial-continuum convergence claim",
            "rtol": 1e-11,
            "atol": 1e-13,
        },
        "methods": ["teacher", "student"],
        "selection": "no tuning or selection on new reference errors",
    }
    write_json(protocol_path, protocol)
    return protocol


def make_reference() -> None:
    path = HERE / "reference.npz"
    if path.exists():
        return
    data = np.load(ORIGINAL / DATA_NAME)
    initial = data[0, 1:101].copy()
    count = 1001
    edges = np.linspace(-4, 1, count + 1)
    times = 10 ** ((edges[:-1] + edges[1:]) / 2)
    n = 100
    h = 1 / (n + 1)
    lap = (
        diags([np.ones(n - 1), -2 * np.ones(n), np.ones(n - 1)], [-1, 0, 1], format="csc") / h**2
    )

    def rhs(t, u):
        return 0.01 * (lap @ u) + u * (1 - u)

    def jac(t, u):
        return 0.01 * lap + diags(1 - 2 * u, format="csc")

    solves = {}
    for method in ("Radau", "BDF"):
        sol = solve_ivp(
            rhs, (0, 10), initial, method=method, jac=jac, rtol=1e-11, atol=1e-13, t_eval=times
        )
        assert sol.success
        solves[method] = sol
    radau = solves["Radau"].y.T
    bdf = solves["BDF"].y.T
    maximum = float(np.max(np.abs(radau - bdf)))
    assert maximum < 1e-7
    np.savez_compressed(
        path,
        times=times,
        initial=initial,
        x=np.arange(1, n + 1) * h,
        radau=radau,
        bdf=bdf,
        macro_mask=times >= 0.21,
    )
    write_json(
        HERE / "reference_checks.json",
        {
            "maximum_absolute_difference": maximum,
            "rmse_difference": float(np.sqrt(np.mean((radau - bdf) ** 2))),
            "minimum_radau": float(radau.min()),
            "solvers": {
                m: {
                    "nfev": int(s.nfev),
                    "njev": int(s.njev),
                    "nlu": int(s.nlu),
                    "success": bool(s.success),
                }
                for m, s in solves.items()
            },
        },
    )


def train_teacher(seed: int, destination: Path):
    path = destination / "teacher.pt"
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = ResidualMLP(101, 100, 128, 3, 0)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model, checkpoint["X_scaler"], checkpoint["y_scaler"]
    seed_all(seed)
    data = np.load(ORIGINAL / DATA_NAME)
    features = data[:, :101].copy()
    features[:, 0] = np.log10(features[:, 0] + 1)
    xs = StandardScaler().fit(features)
    ys = StandardScaler().fit(np.maximum(data[:, 101:], 0))
    dataset = MultiConditionReactionDataset(
        xs.transform(features), ys.transform(np.maximum(data[:, 101:], 0))
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0)
    model = ResidualMLP(101, 100, 128, 3, 0)
    initial_hash = state_hash(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", factor=0.5, patience=50
    )
    best = np.inf
    best_state = None
    history = []
    started = time.perf_counter()
    for epoch in range(TEACHER_EPOCHS):
        loss, rmse = train_teacher_epoch(
            model, loader, optimizer, torch.nn.MSELoss(), torch.device("cpu")
        )
        if not np.isfinite(loss):
            raise ValueError(f"Teacher nonfinite seed={seed}, epoch={epoch}")
        if loss < best:
            best = loss
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        scheduler.step(loss)
        history.append(
            {
                "epoch": epoch + 1,
                "mse": float(loss),
                "batch_averaged_rmse": float(rmse),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if (epoch + 1) % 500 == 0:
            print(
                f"Teacher seed {seed}: {epoch+1}/{TEACHER_EPOCHS}, loss={loss:.6g}, elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )
    model.load_state_dict(best_state)
    model.eval()
    checkpoint = {
        "model_state_dict": best_state,
        "X_scaler": xs,
        "y_scaler": ys,
        "seed": seed,
        "epoch": best_epoch,
        "epochs_completed": TEACHER_EPOCHS,
        "model_type": "ResidualMLP",
        "n_grid": 100,
        "input_size": 101,
        "output_size": 100,
        "initial_state_sha256": initial_hash,
        "final_rng_sha256": rng_hash(),
        "history": history,
        "wall_seconds": time.perf_counter() - started,
        "protocol_sha256": sha(HERE / "protocol.json"),
    }
    torch.save(checkpoint, path)
    write_json(destination / "teacher_history.json", history)
    return model, xs, ys


def dense_and_hmm(seed: int, model, xs, ys, destination: Path):
    path = destination / "dense_hmm.npz"
    if path.exists():
        return dict(np.load(path))
    times = np.r_[0, np.logspace(-4, 1, 4999)]
    initial = np.load(ORIGINAL / DATA_NAME)[0, 1:101]
    physical_features = np.column_stack([times, np.tile(initial, (len(times), 1))])
    features = physical_features.copy()
    features[:, 0] = np.log10(features[:, 0] + 1)
    features_norm = xs.transform(features)
    with torch.no_grad():
        outputs = np.vstack(
            [
                model(torch.tensor(features_norm[i : i + 1024], dtype=torch.float32)).numpy()
                for i in range(0, len(times), 1024)
            ]
        )
    raw_outputs = ys.inverse_transform(outputs)
    outputs = np.clip(raw_outputs, 0, 1)
    dense = np.column_stack([physical_features, outputs])
    clusterer = FisherKPPHMMClustering(n_components=2, random_state=seed)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as warning_log:
        warnings.simplefilter("always")
        phases, reconstructed, scaled, clean, metadata, lengths = clusterer.fit_hmm(
            dense, n_key_points=50
        )
    if scaled is None:
        raise RuntimeError(f"HMM failed for seed {seed}; no time-based fallback accepted")
    likelihood, posterior = clusterer.model.score_samples(scaled, lengths=lengths)
    assert scaled.shape[0] == 4999
    gammas = posterior
    transitions = clusterer.model.transmat_
    np.savez_compressed(
        path,
        dense=dense,
        dense_raw_outputs=raw_outputs,
        X_norm=features_norm[1:],
        teacher_outputs=outputs[1:],
        gammas=gammas,
        transition_matrix=transitions,
        hmm_features=scaled,
        hmm_phases=phases,
        hmm_clean_labels=clean,
        hmm_means=clusterer.model.means_,
        hmm_covars=clusterer.model.covars_,
        hmm_startprob=clusterer.model.startprob_,
        hmm_scaler_mean=clusterer.scaler.mean_,
        hmm_scaler_scale=clusterer.scaler.scale_,
        key_grid_indices=metadata["key_grid_idx"],
    )
    with (destination / "hmm.pkl").open("wb") as stream:
        pickle.dump(clusterer, stream)
    write_json(
        destination / "hmm_report.json",
        {
            "seed": seed,
            "features_shape": list(scaled.shape),
            "sequence_lengths": [int(v) for v in lengths],
            "log_likelihood": float(likelihood),
            "iterations": int(clusterer.model.monitor_.iter),
            "converged": bool(clusterer.model.monitor_.converged),
            "transitions": transitions.tolist(),
            "init_params": clusterer.model.init_params,
            "params": clusterer.model.params,
            "warnings": [str(w.message) for w in warning_log],
            "wall_seconds": time.perf_counter() - started,
            "dense_clipped_fraction": float(np.mean(raw_outputs != outputs)),
        },
    )
    return dict(np.load(path))


def train_student(seed: int, teacher, xs, ys, data, destination: Path):
    path = destination / "student.pt"
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = ResidualMLP(101, 100, 128, 1, 0)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        return model
    seed_all(seed)
    Xn = data["X_norm"]
    yn = ys.transform(data["teacher_outputs"])
    with torch.no_grad():
        hidden = np.vstack(
            [
                teacher.get_hidden_representation(
                    torch.tensor(Xn[i : i + 256], dtype=torch.float32)
                ).numpy()
                for i in range(0, len(Xn), 256)
            ]
        )
    t_feature = np.log10(data["dense"][1:, 0] + 1)
    dt = np.median(np.diff(np.unique(t_feature)))
    timescales = estimate_phase_timescales(data["transition_matrix"], dt, 7)
    model = ResidualMLP(101, 100, 128, 1, 0)
    initial_hash = state_hash(model)
    # Original shape check consumes this random draw before projection init.
    model.get_hidden_representation(torch.randn(1, 101))
    dataset = PAKDDataset(Xn, yn, hidden, data["gammas"], timescales, weight_power=7)
    loader = DataLoader(dataset, batch_size=64, shuffle=True, num_workers=0)
    loss_fn = PAKDLoss(128, 128, True, 0.7, 0.3, 0.01, 1)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(loss_fn.parameters()), lr=0.01, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, "min", factor=0.5, patience=20
    )
    history = []
    started = time.perf_counter()
    for epoch in range(STUDENT_EPOCHS):
        values = train_student_epoch(
            model, loader, optimizer, loss_fn, torch.device("cpu"), hidden_layer="last"
        )
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Student nonfinite seed={seed}, epoch={epoch}")
        scheduler.step(values[0])
        history.append(
            {
                "epoch": epoch + 1,
                "total": float(values[0]),
                "output": float(values[1]),
                "hidden": float(values[2]),
                "smoothness": float(values[3]),
                "transition_score": float(values[4]),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if (epoch + 1) % 100 == 0:
            print(
                f"Student seed {seed}: {epoch+1}/{STUDENT_EPOCHS}, loss={values[0]:.6g}, elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )
    model.eval()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "projection_state_dict": loss_fn.projection.state_dict(),
            "X_scaler": xs,
            "y_scaler": ys,
            "seed": seed,
            "epochs_completed": STUDENT_EPOCHS,
            "model_type": "ResidualMLP",
            "n_grid": 100,
            "input_size": 101,
            "output_size": 100,
            "initial_state_sha256": initial_hash,
            "final_rng_sha256": rng_hash(),
            "history": history,
            "wall_seconds": time.perf_counter() - started,
            "protocol_sha256": sha(HERE / "protocol.json"),
        },
        path,
    )
    write_json(destination / "student_history.json", history)
    np.savez_compressed(
        destination / "student_training_targets.npz",
        X_norm=Xn,
        y_norm=yn,
        teacher_hidden=hidden,
        phase_timescales=timescales,
        phase_weights=dataset.phase_weights.numpy(),
        gammas=data["gammas"],
        transformed_time_median_dt=dt,
    )
    return model


def evaluate(seed: int, models, xs, ys, destination: Path) -> list[dict]:
    reference = np.load(HERE / "reference.npz")
    times, truth = reference["times"], reference["radau"]
    features = np.column_stack(
        [np.log10(times + 1), np.tile(reference["initial"], (len(times), 1))]
    )
    tensor = torch.tensor(xs.transform(features), dtype=torch.float32)
    arrays = {"times": times, "truth": truth}
    records = []
    for method, model in models.items():
        with torch.no_grad():
            pred = ys.inverse_transform(model(tensor).numpy())
        arrays[method] = pred
        clipped = np.clip(pred, 0, 1.05)
        macro = times >= 0.21
        rmse = lambda y, mask: float(np.sqrt(np.mean((y[mask] - truth[mask]) ** 2)))
        row = {
            "case": "FisherKPP",
            "seed": seed,
            "method": method,
            "macro_nrmse": rmse(pred, macro),
            "full_nrmse": rmse(pred, np.ones(len(times), dtype=bool)),
            "macro_rmse": rmse(pred, macro),
            "full_rmse": rmse(pred, np.ones(len(times), dtype=bool)),
            "reference_type": "n100_method_of_lines_Radau_rtol1e-11_atol1e-13",
            "macro_cutoff": 0.21,
            "sensitivity_0p1_nrmse": rmse(pred, times >= 0.1),
            "sensitivity_1_nrmse": rmse(pred, times >= 1),
            "macro_clip_nrmse": rmse(clipped, macro),
            "full_clip_nrmse": rmse(clipped, np.ones(len(times), dtype=bool)),
            "prediction_min": float(pred.min()),
            "prediction_max": float(pred.max()),
            "macro_mean_density_rmse": float(
                np.sqrt(np.mean((pred[macro].mean(axis=1) - truth[macro].mean(axis=1)) ** 2))
            ),
            "full_relative_l2": float(np.linalg.norm(pred - truth) / np.linalg.norm(truth)),
            "macro_relative_l2": float(
                np.linalg.norm(pred[macro] - truth[macro]) / np.linalg.norm(truth[macro])
            ),
        }
        records.append(row)
    np.savez_compressed(destination / "predictions.npz", **arrays)
    write_json(destination / "metrics.json", records)
    return records


def finish() -> None:
    records = []
    for seed in SEEDS:
        path = HERE / f"seed_{seed}" / "metrics.json"
        if path.exists():
            records.extend(json.loads(path.read_text()))
    if records:
        with (HERE / "metrics.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    summary = {"completed_seeds": sorted({r["seed"] for r in records}), "metrics": {}}
    for method in ("teacher", "student"):
        subset = [r for r in records if r["method"] == method]
        if subset:
            summary["metrics"][method] = {
                key: {
                    "mean": float(np.mean([r[key] for r in subset])),
                    "sample_sd": (
                        float(np.std([r[key] for r in subset], ddof=1))
                        if len(subset) > 1
                        else None
                    ),
                }
                for key in (
                    "macro_nrmse",
                    "full_nrmse",
                    "sensitivity_0p1_nrmse",
                    "sensitivity_1_nrmse",
                )
            }
    write_json(HERE / "summary.json", summary)
    for name, digest in json.loads((HERE / "protocol.json").read_text())["source_sha256"].items():
        assert sha(ORIGINAL / name) == digest, name
    assert (
        sha(ORIGINAL / DATA_NAME)
        == json.loads((HERE / "protocol.json").read_text())["data_sha256"]
    )
    manifest = {
        str(p.relative_to(HERE)): sha(p)
        for p in HERE.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    write_json(HERE / "manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS)
    global HERE, TEACHER_EPOCHS, STUDENT_EPOCHS
    parser.add_argument("--out", type=Path, default=Path("_outputs/fisher"))
    parser.add_argument(
        "--smoke", action="store_true", help="One epoch per network in a separate directory"
    )
    args = parser.parse_args()
    HERE = args.out.resolve() / ("smoke" if args.smoke else "full")
    HERE.mkdir(parents=True, exist_ok=True)
    TEACHER_EPOCHS, STUDENT_EPOCHS = (1, 1) if args.smoke else (4000, 1000)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    prep()
    make_reference()
    for seed in SEEDS if args.seed is None else (args.seed,):
        destination = HERE / f"seed_{seed}"
        destination.mkdir(exist_ok=True)
        with (destination / "run.log").open(
            "a", buffering=1
        ) as stream, contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            print(f"Starting/resuming pipeline seed {seed}", flush=True)
            teacher, xs, ys = train_teacher(seed, destination)
            data = dense_and_hmm(seed, teacher, xs, ys, destination)
            student = train_student(seed, teacher, xs, ys, data, destination)
            rows = evaluate(seed, {"teacher": teacher, "student": student}, xs, ys, destination)
            print(json.dumps(rows, indent=2), flush=True)
        print(f"Completed pipeline seed {seed}", flush=True)
        finish()


if __name__ == "__main__":
    main()
