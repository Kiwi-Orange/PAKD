"""Resumable MM teacher, HMM and student fits and product RMSE for Table 2."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time

sys.dont_write_bytecode = True
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import torch
from scipy.integrate import solve_ivp
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parents[2] / "MMReaction"
SEEDS = (42, 142, 242)
SOURCES = ("models.py", "PAKD.py", "HMM_clustering.py")
OBSERVATIONS = ORIGINAL / "data/teacher/observations.npz"
CONTEXTS = ORIGINAL / "data/kd/teacher_queries.npz"
EVALUATION = HERE / "eval_common.npz"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def save_torch(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def save_npz(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def locked(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Frozen protocol differs: {path}")
    else:
        write(path, data)


def modules():
    sys.path.insert(0, str(ORIGINAL))
    return tuple(
        importlib.import_module(name) for name in ("models", "PAKD", "HMM_clustering")
    )


def prepare(smoke):
    """Record the exact data and source identities before training or resuming."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if any(ROOT.iterdir()) and not (ROOT / "protocol.json").exists():
        raise ValueError(
            "Choose a new output directory or an existing experiment directory."
        )
    protocol = {
        "smoke": smoke,
        "seeds": [42] if smoke else list(SEEDS),
        "source_sha256": {name: sha(ORIGINAL / name) for name in SOURCES},
        "runner_sha256": sha(__file__),
        "input_sha256": {p.name: sha(p) for p in (OBSERVATIONS, CONTEXTS, EVALUATION)},
        "teacher": {
            "maximum_epochs": 1 if smoke else 3000,
            "batch_size": 64,
            "early_stop_patience": 500,
        },
        "dense": {"conditions": 2 if smoke else 250, "points_per_condition": 5000},
        "student": {"epochs": 1 if smoke else 500, "batch_size": 512},
    }
    with np.load(CONTEXTS) as data:
        contexts = data["initial"]
    with np.load(OBSERVATIONS) as data:
        obs = data["observed"]
    assert obs.shape == (50000, 9) and contexts.shape == (250, 4)
    with np.load(EVALUATION) as common:
        assert common["reference"].shape == (24, 1001, 4)
        assert common["thresholds"][1] == 0.01
        for ic in common["conditions"]:
            if np.any(np.all(contexts == ic, axis=1)) or np.any(
                np.all(obs[::1000, 1:5] == ic, axis=1)
            ):
                raise ValueError("Evaluation state overlaps training.")
    locked(ROOT / "protocol.json", protocol)
    return protocol


def seed_folder(seed):
    if seed not in SEEDS:
        raise ValueError("Unregistered seed")
    path = ROOT / f"seed_{seed}"
    path.mkdir(exist_ok=True)
    return path


def tensor_input(data, scaler):
    x = np.array(data[:, :5], copy=True)
    x[:, 0] = np.log10(x[:, 0] + 1e-12)
    return torch.from_numpy(scaler.transform(x).astype(np.float32))


def progress(folder, **details):
    write(
        folder / "status.json",
        {
            "seed": int(folder.name.split("_")[-1]),
            "updated_unix": time.time(),
            **details,
        },
    )


def train_teacher(seed, p, mods):
    folder = seed_folder(seed)
    final = folder / "teacher.pt"
    if final.exists():
        return
    models, _, _ = mods
    torch.manual_seed(seed)
    np.random.seed(seed)
    with np.load(OBSERVATIONS) as observations:
        data = observations["observed"]
    x0 = data[:, :5].copy()
    x0[:, 0] = np.log10(x0[:, 0] + 1e-12)
    xs, ys = StandardScaler().fit(x0), StandardScaler().fit(data[:, 5:9])
    x = torch.from_numpy(xs.transform(x0).astype(np.float32))
    y = torch.from_numpy(ys.transform(data[:, 5:9]).astype(np.float32))
    model = models.ResidualMLP(hidden_dim=128, num_blocks=3)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, "min", factor=0.5, patience=50
    )
    gen = torch.Generator().manual_seed(seed)
    weights = torch.tensor([1.0, 1.0, 1.0, 1e4])
    start_epoch, best, patience, elapsed, history = 0, float("inf"), 0, 0.0, []
    if (folder / "teacher_last.pt").exists():
        ck = torch.load(
            folder / "teacher_last.pt", map_location="cpu", weights_only=False
        )
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        gen.set_state(ck["shuffle_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        start_epoch, best, patience, elapsed, history = (
            ck["next_epoch"],
            ck["best_loss"],
            ck["patience"],
            ck["elapsed_seconds"],
            ck["history"],
        )
    batch = p["teacher"]["batch_size"]
    for epoch in range(start_epoch, p["teacher"]["maximum_epochs"]):
        tick = time.perf_counter()
        permutation = torch.randperm(len(x), generator=gen)
        model.train()
        total = rmse = 0.0
        for start in range(0, len(x), batch):
            idx = permutation[start : start + batch]
            opt.zero_grad()
            pred = model(x[idx])
            loss = (((pred - y[idx]) ** 2) * weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
            rmse += float(torch.sqrt(((pred - y[idx]) ** 2).mean()).detach()) * len(idx)
        value = total / len(x)
        improved = value < best
        if improved:
            best, patience = value, 0
        else:
            patience += 1
        scheduler.step(value)
        elapsed += time.perf_counter() - tick
        history.append(
            {
                "epoch": epoch + 1,
                "loss": value,
                "rmse": rmse / len(x),
                "lr": opt.param_groups[0]["lr"],
            }
        )
        ck = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "shuffle_rng_state": gen.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "next_epoch": epoch + 1,
            "best_loss": best,
            "patience": patience,
            "elapsed_seconds": elapsed,
            "history": history,
            "X_scaler": xs,
            "y_scaler": ys,
            "model_type": "ResidualMLP",
            "hidden_dim": 128,
            "num_layers": 3,
            "dropout": 0.0,
            "seed": seed,
            "protocol_sha256": sha(ROOT / "protocol.json"),
        }
        save_torch(folder / "teacher_last.pt", ck)
        if improved:
            save_torch(folder / "teacher_best.pt", ck)
        progress(
            folder,
            stage="teacher",
            completed_epochs=epoch + 1,
            maximum_epochs=p["teacher"]["maximum_epochs"],
            elapsed_training_seconds=elapsed,
            loss=value,
        )
        if (epoch + 1) % 100 == 0:
            print(
                f"seed{seed} Teacher {epoch+1}/3000 loss={value:.6g} elapsed={elapsed/60:.1f}min",
                flush=True,
            )
        if patience >= p["teacher"]["early_stop_patience"]:
            break
    ck = torch.load(folder / "teacher_best.pt", map_location="cpu", weights_only=False)
    ck.update(
        selected_by="minimum training loss",
        completed_epochs=len(history),
        full_history=history,
        total_elapsed_seconds=elapsed,
        trained_updates=len(history) * math.ceil(len(x) / batch),
    )
    save_torch(final, ck)
    progress(
        folder,
        stage="teacher_complete",
        completed_epochs=len(history),
        best_epoch=ck["next_epoch"],
        elapsed_training_seconds=elapsed,
    )


def dense_and_hmm(seed, p, mods):
    folder = seed_folder(seed)
    models, pakd, hmm_module = mods
    if not (folder / "dense.npy").exists():
        progress(folder, stage="dense_generation")
        ck = torch.load(folder / "teacher.pt", map_location="cpu", weights_only=False)
        net = models.ResidualMLP(hidden_dim=128, num_blocks=3)
        net.load_state_dict(ck["model_state_dict"])
        net.eval()
        times = np.geomspace(1e-8, 100.0, 5000)
        with np.load(CONTEXTS) as archive:
            contexts = archive["initial"][: p["dense"]["conditions"]]
        temp = folder / "dense.tmp.npy"
        dense = np.lib.format.open_memmap(
            temp, mode="w+", shape=(len(contexts) * len(times), 9), dtype=np.float64
        )
        with torch.no_grad():
            for i, ic in enumerate(contexts):
                data = np.column_stack(
                    (times, np.tile(ic, (5000, 1)), np.zeros((5000, 4)))
                )
                xn = tensor_input(data, ck["X_scaler"])
                yp = ck["y_scaler"].inverse_transform(net(xn).numpy())
                data[:, 5:9] = np.maximum(yp, 0.0)
                dense[i * 5000 : (i + 1) * 5000] = data
        dense.flush()
        del dense
        temp.replace(folder / "dense.npy")
    if not (folder / "hmm_data.npz").exists():
        progress(folder, stage="hmm")
        dense = np.load(folder / "dense.npy")
        clusterer = hmm_module.MMReactionHMMClustering(
            n_components=2, random_state=seed
        )
        with (folder / "hmm_log.txt").open("a") as log, contextlib.redirect_stdout(
            log
        ), contextlib.redirect_stderr(log):
            labels, reconstructed = clusterer.fit_hmm(dense)
            features, conservation = clusterer.prepare_features(dense)
            valid = np.all(np.isfinite(features), axis=1)
            features_scaled = clusterer.scaler.transform(features[valid])
            seq = clusterer.detect_sequence_boundaries(dense)
            final_lengths, start = [], 0
            for length in [max(1, v - 1) for v in seq]:
                end = start + length
                if end <= len(valid):
                    count = int(np.sum(valid[start:end]))
                    if count > 0:
                        final_lengths.append(count)
                start = end
            if sum(final_lengths) != len(features_scaled):
                final_lengths = [len(features_scaled)]
            posterior = []
            start = 0
            for length in final_lengths:
                _, post = clusterer.model.score_samples(
                    features_scaled[start : start + length], lengths=[length]
                )
                posterior.append(post)
                start += length
            post = np.vstack(posterior)
            post = clusterer.adjust_gammas_from_corrected_labels(
                post, clusterer.phase_labels_original, clusterer.phase_labels_corrected
            )
        gamma = np.zeros((len(features), 2))
        gamma[valid] = post
        gamma[~valid] = 0.5
        rows = conservation["original_indices"]
        if (
            not np.isfinite(gamma).all()
            or not np.isfinite(clusterer.model.transmat_).all()
        ):
            raise ValueError("Nonfinite HMM result.")
        save_npz(
            folder / "hmm_data.npz",
            physical_times=dense[rows, 0],
            logged_times=np.log10(dense[rows, 0] + 1e-12),
            row_indices=rows,
            gammas=gamma,
            transition_matrix=clusterer.model.transmat_,
            labels=labels,
            final_sequence_lengths=np.asarray(final_lengths),
        )
        with (folder / "hmm.pkl.tmp").open("wb") as f:
            pickle.dump(clusterer, f)
        (folder / "hmm.pkl.tmp").replace(folder / "hmm.pkl")
        write(
            folder / "hmm_summary.json",
            {
                "seed": seed,
                "sample_count": len(gamma),
                "original_sequences": len(seq),
                "actual_final_sequence_lengths": final_lengths,
                "iterations": clusterer.model.monitor_.iter,
                "reported_converged": bool(clusterer.model.monitor_.converged),
                "log_likelihood_history": [
                    float(v) for v in clusterer.model.monitor_.history
                ],
                "transition_matrix": clusterer.model.transmat_.tolist(),
                "source": "Unmodified original HMM algorithm; original sequence fallback and posterior corrections retained",
            },
        )
    if not (folder / "student_data_ready.json").exists():
        progress(folder, stage="student_data")
        ck = torch.load(folder / "teacher.pt", map_location="cpu", weights_only=False)
        net = models.ResidualMLP(hidden_dim=128, num_blocks=3)
        net.load_state_dict(ck["model_state_dict"])
        net.eval()
        dense = np.load(folder / "dense.npy", mmap_mode="r")
        with np.load(folder / "hmm_data.npz") as h:
            rows, gamma, transition = (
                h["row_indices"],
                h["gammas"],
                h["transition_matrix"],
            )
            times = h["physical_times"]
        x0 = np.column_stack((np.log10(times + 1e-12), dense[rows, 1:5]))
        x = ck["X_scaler"].transform(x0).astype(np.float32)
        y = ck["y_scaler"].transform(dense[rows, 5:9]).astype(np.float32)
        hidden = np.empty((len(x), 128), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(x), 4096):
                hidden[start : start + 4096] = net.get_hidden_representation(
                    torch.from_numpy(x[start : start + 4096])
                ).numpy()
        dt = float(np.median(np.diff(np.unique(times))))
        tau = pakd.estimate_phase_timescales(transition, dt, 7.0)
        dataset = pakd.PAKDDataset(x, y, hidden, gamma, tau, 7.0)
        for name, value in (
            ("student_x", x),
            ("student_y", y),
            ("teacher_hidden", hidden),
            ("phase_weights", dataset.phase_weights.numpy()),
            ("gammas", dataset.gammas_raw.numpy()),
        ):
            np.save(folder / f"{name}.npy", value)
        write(
            folder / "student_data_ready.json",
            {
                "samples": len(x),
                "dt": dt,
                "phase_timescales": tau.tolist(),
                "weight_min": float(dataset.phase_weights.min()),
                "weight_max": float(dataset.phase_weights.max()),
                "weight_mean": float(dataset.phase_weights.mean()),
                "dense_sha256": sha(folder / "dense.npy"),
                "hmm_data_sha256": sha(folder / "hmm_data.npz"),
                "single_log_time": True,
            },
        )


def train_student(seed, p, mods):
    folder = seed_folder(seed)
    if (folder / "student.pt").exists():
        return
    models, pakd, _ = mods
    torch.manual_seed(seed)
    np.random.seed(seed)
    # All fixed cached arrays are read-only files; writable in-memory copies
    # avoid undefined writes through a readonly mmap when torch gathers rows.
    x, y, hidden, weight, gamma = [
        torch.from_numpy(np.load(folder / f"{name}.npy"))
        for name in (
            "student_x",
            "student_y",
            "teacher_hidden",
            "phase_weights",
            "gammas",
        )
    ]
    net = models.ResidualMLP(hidden_dim=128, num_blocks=1)
    # The original script probes Student hidden size before constructing projection.
    _ = net.get_hidden_representation(torch.randn(1, 5))
    loss_fn = pakd.PAKDLoss(128, 128, True, 0.7, 0.3, 0.01, 1.0)
    opt = torch.optim.Adam(
        list(net.parameters()) + list(loss_fn.parameters()), lr=0.01, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, "min", factor=0.5, patience=20
    )
    gen = torch.Generator().manual_seed(seed)
    start_epoch, elapsed, history = 0, 0.0, []
    if (folder / "student_last.pt").exists():
        ck = torch.load(
            folder / "student_last.pt", map_location="cpu", weights_only=False
        )
        net.load_state_dict(ck["model_state_dict"])
        loss_fn.projection.load_state_dict(ck["projection_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        gen.set_state(ck["shuffle_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"])
        start_epoch, elapsed, history = (
            ck["next_epoch"],
            ck["elapsed_seconds"],
            ck["history"],
        )
    for epoch in range(start_epoch, p["student"]["epochs"]):
        tick = time.perf_counter()
        net.train()
        perm = torch.randperm(len(x), generator=gen)
        totals, batches = np.zeros(5), 0
        for start in range(0, len(x), 512):
            idx = perm[start : start + 512]
            xb = x[idx]
            pred = net(xb)
            h = net.get_hidden_representation(xb)
            opt.zero_grad()
            losses = loss_fn(pred, y[idx], h, hidden[idx], weight[idx], gamma[idx])
            losses[0].backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            totals += [
                float(v.detach()) if torch.is_tensor(v) else float(v) for v in losses
            ]
            batches += 1
        avg = totals / batches
        scheduler.step(avg[0])
        elapsed += time.perf_counter() - tick
        history.append(
            dict(
                epoch=epoch + 1,
                total=float(avg[0]),
                output=float(avg[1]),
                hidden=float(avg[2]),
                smoothness=float(avg[3]),
                transition_score=float(avg[4]),
                lr=opt.param_groups[0]["lr"],
            )
        )
        ck = {
            "model_state_dict": net.state_dict(),
            "projection_state_dict": loss_fn.projection.state_dict(),
            "optimizer_state_dict": opt.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "shuffle_rng_state": gen.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "next_epoch": epoch + 1,
            "elapsed_seconds": elapsed,
            "history": history,
            "model_type": "ResidualMLP",
            "hidden_dim": 128,
            "num_blocks": 1,
            "seed": seed,
            "protocol_sha256": sha(ROOT / "protocol.json"),
        }
        save_torch(folder / "student_last.pt", ck)
        progress(
            folder,
            stage="student",
            completed_epochs=epoch + 1,
            maximum_epochs=p["student"]["epochs"],
            elapsed_training_seconds=elapsed,
            loss=float(avg[0]),
        )
        if (epoch + 1) % 10 == 0:
            print(
                f"seed{seed} Student {epoch+1}/500 loss={avg[0]:.6g} elapsed={elapsed/60:.1f}min",
                flush=True,
            )
    teacher = torch.load(folder / "teacher.pt", map_location="cpu", weights_only=False)
    ck.update(
        X_scaler=teacher["X_scaler"],
        y_scaler=teacher["y_scaler"],
        trained_updates=len(history) * math.ceil(len(x) / 512),
        dropout=0.0,
        selected_by="Final epoch",
    )
    save_torch(folder / "student.pt", ck)
    progress(
        folder,
        stage="complete",
        completed_student_epochs=len(history),
        elapsed_student_seconds=elapsed,
    )


def predict(ck, common, blocks, models):
    net = models.ResidualMLP(hidden_dim=128, num_blocks=blocks)
    net.load_state_dict(ck["model_state_dict"])
    net.eval()
    conditions, times = common["conditions"], common["times"]
    x = np.empty((len(conditions), len(times), 5))
    x[:, :, 0] = np.log10(times[None, :] + 1e-12)
    x[:, :, 1:] = conditions[:, None, :]
    x = ck["X_scaler"].transform(x.reshape(-1, 5)).astype(np.float32)
    pieces = []
    with torch.no_grad():
        for start in range(0, len(x), 4096):
            pieces.append(net(torch.from_numpy(x[start : start + 4096])).numpy())
    return (
        ck["y_scaler"]
        .inverse_transform(np.concatenate(pieces))
        .reshape(common["reference"].shape)
    )


def qssa_prediction(common):
    predictions = []
    checks = []
    for i, ic in enumerate(common["conditions"]):
        et, s0 = ic[:2]

        def rhs(t, y):
            c = et * y[0] / (0.11 + y[0])
            return np.array([-c, c])

        def jac(t, y):
            d = et * 0.11 / (0.11 + y[0]) ** 2
            return np.array([[-d, 0.0], [d, 0.0]])

        solutions = []
        for method in ("Radau", "BDF"):
            sol = solve_ivp(
                rhs,
                (1e-8, 100.0),
                [s0, 0.0],
                method=method,
                jac=jac,
                dense_output=True,
                rtol=2e-11,
                atol=1e-10,
            )
            if not sol.success:
                raise ValueError(f"QSSA solve failed: {sol.message}")
            s, prod = sol.sol(common["times"])
            c = et * s / (0.11 + s)
            solutions.append(np.column_stack((et - c, s, c, prod)))
        difference = float(
            np.max(abs(solutions[0] - solutions[1]) / common["scales"][i])
        )
        if difference > 1e-7:
            raise ValueError("Independent QSSA integrators disagree")
        predictions.append(solutions[0])
        checks.append(
            {"condition_index": i, "radau_bdf_max_normalized_difference": difference}
        )
    return np.stack(predictions), checks


def score(pred, common):
    truth = common["reference"]
    error = np.asarray(pred, dtype=np.float64) - truth
    scales = common["scales"]
    slow = common["times"][None, :] > common["boundary_times"][:, 1, None]

    def masked_mse(a):
        return np.sum(a * slow, axis=1) / slow.sum(1)

    p2 = error[:, :, 3] ** 2
    pn2 = p2 / scales[:, None, 3] ** 2
    four2 = ((error / scales[:, None, :]) ** 2).mean(2)
    return {
        "macro_nrmse": float(np.sqrt(masked_mse(pn2).mean())),
        "full_nrmse": float(np.sqrt(pn2.mean())),
        "macro_rmse": float(np.sqrt(masked_mse(p2).mean())),
        "full_rmse": float(np.sqrt(p2.mean())),
        "four_species_macro_nrmse": float(np.sqrt(masked_mse(four2).mean())),
        "four_species_full_nrmse": float(np.sqrt(four2.mean())),
        "negative_fraction": float(np.mean(pred < 0)),
    }


def evaluate(mods, p):
    models, _, _ = mods
    with np.load(EVALUATION) as src:
        common = {key: src[key] for key in src.files}
    rows, predictions, sources = [], {}, []
    for seed in p["seeds"]:
        folder = seed_folder(seed)
        for method, blocks in (("teacher", 3), ("student", 1)):
            path = folder / f"{method}.pt"
            if not path.exists():
                continue
            ck = torch.load(path, map_location="cpu", weights_only=False)
            pred = predict(ck, common, blocks, models)
            predictions[f"{method}_seed{seed}"] = pred
            rows.append(
                {
                    "case": "MM",
                    "seed": seed,
                    "method": method,
                    **score(pred, common),
                    "reference_type": "High-accuracy physical MM Radau; independently defined 1% tQSSA slow boundary",
                }
            )
            sources.append(
                {
                    "seed": seed,
                    "method": method,
                    "path": str(path.relative_to(ROOT)),
                    "sha256": sha(path),
                }
            )
    qssa, qchecks = qssa_prediction(common)
    predictions["qssa"] = qssa
    rows.append(
        {
            "case": "MM",
            "seed": "deterministic",
            "method": "qssa",
            **score(qssa, common),
            "reference_type": "Same physical reference; high-accuracy original QSSA equations, no Euler discretization error",
        }
    )
    with (ROOT / "metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_npz(ROOT / "predictions.npz", **predictions)
    if not np.isfinite([[row["macro_rmse"], row["full_rmse"]] for row in rows]).all():
        raise ValueError("Nonfinite RMSE.")
    status = "smoke" if p["smoke"] else ("complete" if len(rows) == 7 else "partial")
    if p["smoke"]:
        assert len(rows) == 3
    print(f"MM {status} metrics saved in {ROOT / 'metrics.csv'}")
    write(
        ROOT / "evaluation_summary.json",
        {
            "status": status,
            "metrics": rows,
            "trained_model_sources": sources,
            "qssa_checks": qchecks,
            "protocol_sha256": sha(ROOT / "protocol.json"),
            "reference_sha256": sha(EVALUATION),
            "predictions_sha256": sha(ROOT / "predictions.npz"),
            "metrics_sha256": sha(ROOT / "metrics.csv"),
        },
    )


def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Separate output directory, reused to resume a run.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One epoch per stage on seed 42 and two dense contexts.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        help="Train one seed. By default train all three.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Recalculate metrics for completed models.",
    )
    args = parser.parse_args()
    ROOT = args.out.resolve()
    if ROOT.is_relative_to(ORIGINAL.resolve()) or ROOT.is_relative_to(HERE):
        parser.error(
            "Choose a separate experiment directory outside the source folders."
        )
    if args.smoke and args.seed not in (None, 42):
        parser.error("Smoke mode uses seed 42.")
    if args.evaluate_only and not (ROOT / "protocol.json").exists():
        parser.error("Specify a completed experiment directory.")
    p = prepare(args.smoke)
    torch.set_num_threads(1)
    mods = modules()
    if not args.evaluate_only:
        for seed in [args.seed] if args.seed is not None else p["seeds"]:
            train_teacher(seed, p, mods)
            dense_and_hmm(seed, p, mods)
            train_student(seed, p, mods)
    evaluate(mods, p)


if __name__ == "__main__":
    main()
