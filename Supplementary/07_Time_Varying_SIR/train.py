"""Train the SIR teacher, fit the HMM and distill the student (Fig. S17)."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
from scipy.integrate import solve_ivp
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "MMReaction"))
from models import ResidualMLP
from PAKD import PAKDDataset, PAKDLoss


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def beta(t, p):
    q = p["parameters"]
    return q["beta_inf"] + (q["beta0"] - q["beta_inf"]) * np.exp(
        -np.asarray(t) / q["Tc"]
    )


def reference_solution(p, method="DOP853"):
    g = p["gamma"]

    def rhs(t, y):
        infection = float(beta(t, p)) * y[0] * y[1]
        removal = g * y[1]
        return [-infection, infection - removal, removal]

    def jac(t, y):
        b = float(beta(t, p))
        return np.array(
            [[-b * y[1], -b * y[0], 0], [b * y[1], b * y[0] - g, 0], [0, g, 0]]
        )

    def peak(t, y):
        return float(beta(t, p)) * y[0] - g

    peak.direction = -1
    kwargs = {"jac": jac} if method == "Radau" else {}
    sol = solve_ivp(
        rhs,
        (0, p["horizon"]),
        p["initial"],
        method=method,
        rtol=p["reference"]["rtol"],
        atol=p["reference"]["atol"],
        dense_output=True,
        events=peak,
        **kwargs,
    )
    assert sol.success, sol.message
    return sol


def features(t, p):
    return np.column_stack(
        [np.log10(1 + np.asarray(t)), np.tile(p["initial"], (len(t), 1))]
    )


def prepare(p, folder):
    write(folder / "protocol.json", p)
    sol, check = reference_solution(p), reference_solution(p, "Radau")
    tobs = np.expm1(np.linspace(0, np.log1p(p["horizon"]), 100))
    tv = np.expm1((np.arange(1000) + 0.5) / 1000 * np.log1p(p["horizon"]))
    tdense = np.expm1(np.linspace(0, np.log1p(p["horizon"]), 5000))
    teval = (np.arange(3200) + 0.5) * 0.05
    val_idx = np.arange(2, 100, 5)
    train_idx = np.setdiff1d(np.arange(100), val_idx)
    ref = sol.sol(teval).T
    radau = check.sol(teval).T
    difference = float(np.max(np.abs(ref - radau)))
    assert (
        difference < 1e-8
        and np.max(np.abs(ref.sum(1) - 1)) < 1e-10
        and ref.min() >= -1e-12
    )
    assert np.min(np.abs(tv[:, None] - tdense[None, :])) > 1e-12
    np.savez_compressed(
        folder / "reference.npz",
        t=teval,
        reference=ref,
        radau=radau,
        observation_t=tobs,
        observation_y=sol.sol(tobs).T,
        train_idx=train_idx,
        validation_idx=val_idx,
        dense_t=tdense,
        kd_validation_t=tv,
        beta=beta(teval, p),
        macro_mask=teval >= p["macro_start"],
    )
    write(
        folder / "reference_checks.json",
        {
            "max_solver_difference": difference,
            "max_conservation_error": float(np.max(np.abs(ref.sum(1) - 1))),
            "minimum": float(ref.min()),
            "I_peak_time": float(sol.t_events[0][0]),
            "I_peak": float(sol.sol(sol.t_events[0][0])[1]),
            "primary_nfev": sol.nfev,
            "check_nfev": check.nfev,
            "protocol_sha256": sha(folder / "protocol.json"),
        },
    )


def state_cpu(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def state_sha(state):
    h = hashlib.sha256()
    for k, v in state.items():
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def forward_shared(model, x):
    h = model.get_hidden_representation(x)
    return model.output_proj(h), h


def train_teacher(seed, p, data, dest, Model):
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = p["teacher"]
    idx, vi = data["train_idx"], data["validation_idx"]
    xs = StandardScaler().fit(features(data["observation_t"][idx], p))
    ys = StandardScaler().fit(data["observation_y"][idx])
    x = torch.tensor(
        xs.transform(features(data["observation_t"][idx], p)), dtype=torch.float32
    )
    y = torch.tensor(ys.transform(data["observation_y"][idx]), dtype=torch.float32)
    vx = torch.tensor(
        xs.transform(features(data["observation_t"][vi], p)), dtype=torch.float32
    )
    vy = torch.tensor(ys.transform(data["observation_y"][vi]), dtype=torch.float32)
    net = Model(4, 3, cfg["width"], cfg["blocks"], 0.0)
    initial_hash = state_sha(net.state_dict())
    opt = torch.optim.Adam(
        net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        factor=cfg["scheduler"]["factor"],
        patience=cfg["scheduler"]["patience"],
        min_lr=cfg["scheduler"]["min_lr"],
    )
    best = progress = np.inf
    stale = 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs_max"] + 1):
        net.train()
        order = torch.randperm(len(x))
        total = 0.0
        for batch in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = (net(x[batch]) - y[batch]).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(batch)
        trainloss = total / len(x)
        net.eval()
        with torch.no_grad():
            vloss = float((net(vx) - vy).square().mean())
        assert np.isfinite(trainloss + vloss)
        if vloss < best:
            best = vloss
            best_state = state_cpu(net)
            best_epoch = epoch
        if vloss < progress - cfg["early_stop"]["min_delta"]:
            progress = vloss
            stale = 0
        else:
            stale += 1
        sched.step(trainloss)
        history.append(
            {
                "epoch": epoch,
                "train_mse": trainloss,
                "validation_mse": vloss,
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if epoch % 250 == 0:
            print(
                f"seed{seed} Teacher {epoch}: train={trainloss:.4g}, val={vloss:.4g}, sec={time.perf_counter()-start:.1f}",
                flush=True,
            )
        if (
            epoch >= cfg["early_stop"]["minimum_epochs"]
            and stale >= cfg["early_stop"]["patience"]
        ):
            break
    ck = {
        "model_state_dict": best_state,
        "terminal_model_state_dict": state_cpu(net),
        "terminal_optimizer_state": opt.state_dict(),
        "terminal_scheduler_state": sched.state_dict(),
        "terminal_rng_state": torch.get_rng_state(),
        "X_scaler": xs,
        "y_scaler": ys,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_completed": epoch,
        "best_validation_mse": best,
        "initial_state_sha256": initial_hash,
        "best_state_sha256": state_sha(best_state),
        "protocol_sha256": sha(dest.parent / "protocol.json"),
        "reference_sha256": sha(dest.parent / "reference.npz"),
        "wall_seconds": time.perf_counter() - start,
        "architecture": cfg,
        "early_stopped": epoch < cfg["epochs_max"],
    }
    torch.save(ck, dest / "teacher.pt")
    write(dest / "teacher_history.json", history)
    net.load_state_dict(best_state)
    net.eval()
    print(
        f"seed{seed} Teacher done {epoch}epochs; selected{best_epoch}; val={best:.5g}",
        flush=True,
    )
    return net, xs, ys


def dense_and_hmm(seed, p, data, dest, net, xs, ys):
    x = xs.transform(features(data["dense_t"], p))
    with torch.no_grad():
        out, hid = forward_shared(net, torch.tensor(x, dtype=torch.float32))
    ynorm = out.numpy().copy()
    hidden = hid.numpy().copy()
    physical = ys.inverse_transform(ynorm)
    t = data["dense_t"]
    rates = np.diff(physical.astype(np.float64), axis=0) / np.diff(t)[:, None]
    ymin, ymax = physical.min(0), physical.max(0)
    yrange = np.where(ymax - ymin == 0, 1, ymax - ymin)
    scale = max(float(np.mean(np.abs(rates[:100]))), 1e-12)
    u = np.log1p(t[1:]) / np.log1p(p["horizon"])
    raw = np.column_stack(
        [
            u,
            (physical[1:] - ymin) / yrange,
            rates / (scale + 1e-12),
            np.linalg.norm(rates / (scale + 1e-12), axis=1),
        ]
    )
    scaler = StandardScaler().fit(raw)
    z = scaler.transform(raw)
    assert np.isfinite(z).all()
    gmm = GaussianMixture(
        2, covariance_type="diag", reg_covar=1e-4, n_init=1, random_state=seed
    ).fit(z)
    model = GaussianHMM(
        2,
        covariance_type="diag",
        n_iter=300,
        tol=1e-4,
        min_covar=1e-4,
        random_state=seed,
        init_params="",
        params="stmc",
    )
    start = gmm.predict_proba(z[:1])[0] + 1e-6
    model.startprob_ = start / start.sum()
    model.transmat_ = np.array([[0.99, 0.01], [0.01, 0.99]])
    model.means_ = gmm.means_.copy()
    model.covars_ = gmm.covariances_.copy()
    model.fit(z)
    gamma = model.predict_proba(z)
    labels = model.predict(z)
    assert (
        gamma.shape == (4999, 2)
        and np.isfinite(gamma).all()
        and np.max(np.abs(gamma.sum(1) - 1)) < 1e-8
    )
    score = -1 / np.log(np.clip(np.diag(model.transmat_), 1e-6, 0.9999))
    score = score / score.max()
    score[np.argmax(score)] *= p["student"]["a"]
    g = gamma / (gamma.sum(1, keepdims=True) + 1e-10)
    raw_w = g @ score
    m1 = float(raw_w.mean() + 1e-8)
    powered = (raw_w / m1) ** p["student"]["p"]
    m2 = float(powered.mean() + 1e-8)
    weight = powered / m2
    result = {
        "t": t[1:],
        "X": x[1:],
        "teacher_output": ynorm[1:],
        "teacher_hidden": hidden[1:],
        "teacher_physical": physical[1:],
        "features": raw,
        "features_scaled": z,
        "gamma": gamma,
        "labels": labels,
        "transition_matrix": model.transmat_,
        "scores": score,
        "weights": weight,
        "weight_mean1": m1,
        "weight_mean2": m2,
        "ymin": ymin,
        "yrange": yrange,
        "rate_scale": scale,
    }
    np.savez_compressed(dest / "dense_hmm.npz", **result)
    with (dest / "hmm.pkl").open("wb") as f:
        pickle.dump({"model": model, "feature_scaler": scaler}, f)
    changes = np.flatnonzero(np.diff(labels) != 0) + 1
    write(
        dest / "hmm_summary.json",
        {
            "transition_matrix": model.transmat_.tolist(),
            "scores": score.tolist(),
            "phase_counts": np.bincount(labels, minlength=2).tolist(),
            "transition_times": t[1:][changes].tolist(),
            "terminal_state": int(labels[-1]),
            "terminal_run_right_censored": True,
            "hmm_converged_flag": bool(model.monitor_.converged),
            "hmm_iterations": model.monitor_.iter,
            "likelihood_history": list(model.monitor_.history),
            "weights_min_max": [float(weight.min()), float(weight.max())],
            "score_interpretation": "regularized grid persistence, not physical mean lifetime",
        },
    )
    print(
        f"seed{seed} HMM complete; states={np.bincount(labels,minlength=2)}, weights=[{weight.min():.3g},{weight.max():.3g}]",
        flush=True,
    )
    return result


def train_student(seed, p, data, dense, dest, teacher, xs, ys, Model):
    torch.manual_seed(seed + 10000)
    np.random.seed(seed + 10000)
    cfg = p["student"]
    ds = PAKDDataset(
        dense["X"],
        dense["teacher_output"],
        dense["teacher_hidden"],
        dense["gamma"],
        dense["scores"],
        weight_power=cfg["p"],
    )
    assert np.allclose(ds.phase_weights.numpy(), dense["weights"], atol=1e-6, rtol=1e-6)
    net = Model(4, 3, cfg["width"], cfg["blocks"], 0.0)
    initial_hash = state_sha(net.state_dict())
    criterion = PAKDLoss(
        p["teacher"]["width"],
        cfg["width"],
        True,
        cfg["output_weight"],
        cfg["hidden_weight"],
        cfg["lambda_pair"],
        cfg["eta"],
    )
    opt = torch.optim.Adam(
        list(net.parameters()) + list(criterion.parameters()),
        lr=cfg["lr"],
        weight_decay=cfg["weight_decay"],
    )
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt,
        factor=cfg["scheduler"]["factor"],
        patience=cfg["scheduler"]["patience"],
        min_lr=cfg["scheduler"]["min_lr"],
    )
    vt = data["kd_validation_t"]
    vx = torch.tensor(xs.transform(features(vt, p)), dtype=torch.float32)
    with torch.no_grad():
        vy, vh = forward_shared(teacher, vx)
    vu = np.log1p(vt)
    u = np.log1p(dense["t"])
    vg = np.column_stack([np.interp(vu, u, dense["gamma"][:, k]) for k in range(2)])
    vg = vg / (vg.sum(1, keepdims=True) + 1e-10)
    vw = ((vg @ dense["scores"]) / float(dense["weight_mean1"])) ** cfg["p"] / float(
        dense["weight_mean2"]
    )
    vg = torch.tensor(vg, dtype=torch.float32)
    vw = torch.tensor(vw, dtype=torch.float32)
    valorder = torch.tensor(
        np.random.default_rng(20261103).permutation(len(vx)), dtype=torch.long
    )
    best = progress = np.inf
    stale = 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, cfg["epochs_max"] + 1):
        net.train()
        order = torch.randperm(len(ds))
        totals = np.zeros(4)
        n = 0
        for batch in order.split(cfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            output, hidden = forward_shared(net, ds.X_processed[batch])
            loss, ol, hl, pair, _ = criterion(
                output,
                ds.teacher_outputs[batch],
                hidden,
                ds.teacher_hidden[batch],
                ds.phase_weights[batch],
                ds.gammas_raw[batch],
            )
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            totals += np.array(
                [
                    float(loss.detach()),
                    float(ol.detach()),
                    float(hl.detach()),
                    float(pair.detach()),
                ]
            ) * len(batch)
            n += len(batch)
        totals /= n
        net.eval()
        with torch.no_grad():
            vo, vhidden = forward_shared(net, vx[valorder])
            vl, vol, vhl, vpair, _ = criterion(
                vo, vy[valorder], vhidden, vh[valorder], vw[valorder], vg[valorder]
            )
            vloss = float(vl)
        assert np.isfinite(vloss + totals.sum())
        if vloss < best:
            best = vloss
            best_state = state_cpu(net)
            best_criterion = state_cpu(criterion)
            best_epoch = epoch
        if vloss < progress - cfg["early_stop"]["min_delta"]:
            progress = vloss
            stale = 0
        else:
            stale += 1
        sched.step(float(totals[0]))
        history.append(
            {
                "epoch": epoch,
                "train_total": float(totals[0]),
                "output": float(totals[1]),
                "hidden": float(totals[2]),
                "pair": float(totals[3]),
                "validation_total": vloss,
                "validation_output": float(vol),
                "validation_hidden": float(vhl),
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if epoch % 100 == 0:
            print(
                f"seed{seed} Student {epoch}: train={totals[0]:.4g}, val={vloss:.4g}, sec={time.perf_counter()-start:.1f}",
                flush=True,
            )
        if (
            epoch >= cfg["early_stop"]["minimum_epochs"]
            and stale >= cfg["early_stop"]["patience"]
        ):
            break
    ck = {
        "model_state_dict": best_state,
        "loss_state_dict": best_criterion,
        "terminal_model_state_dict": state_cpu(net),
        "terminal_loss_state_dict": state_cpu(criterion),
        "terminal_optimizer_state": opt.state_dict(),
        "terminal_scheduler_state": sched.state_dict(),
        "terminal_rng_state": torch.get_rng_state(),
        "X_scaler": xs,
        "y_scaler": ys,
        "seed": seed,
        "student_rng_seed": seed + 10000,
        "best_epoch": best_epoch,
        "epochs_completed": epoch,
        "best_validation_total": best,
        "initial_state_sha256": initial_hash,
        "best_state_sha256": state_sha(best_state),
        "protocol_sha256": sha(dest.parent / "protocol.json"),
        "teacher_sha256": sha(dest / "teacher.pt"),
        "dense_hmm_sha256": sha(dest / "dense_hmm.npz"),
        "architecture": cfg,
        "wall_seconds": time.perf_counter() - start,
        "early_stopped": epoch < cfg["epochs_max"],
    }
    torch.save(ck, dest / "student.pt")
    write(dest / "student_history.json", history)
    net.load_state_dict(best_state)
    net.eval()
    print(
        f"seed{seed} Student done {epoch}epochs; selected{best_epoch}; val={best:.5g}",
        flush=True,
    )
    return net


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run two epochs per stage on the first seed.",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    folder = args.out
    p = json.loads(Path(__file__).with_name("protocol.json").read_text())
    if args.smoke:
        p["teacher"]["epochs_max"] = p["student"]["epochs_max"] = 2
        p["seeds"] = p["seeds"][:1]
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        parser.error("Choose an empty output directory.")
    prepare(p, folder)
    data = dict(np.load(folder / "reference.npz"))
    t = data["t"]
    rows = []
    for seed in p["seeds"]:
        dest = folder / f"seed_{seed}"
        dest.mkdir()
        teacher, xs, ys = train_teacher(seed, p, data, dest, ResidualMLP)
        dense = dense_and_hmm(seed, p, data, dest, teacher, xs, ys)
        student = train_student(
            seed, p, data, dense, dest, teacher, xs, ys, ResidualMLP
        )
        x = torch.tensor(xs.transform(features(t, p)), dtype=torch.float32)
        outputs = {}
        for name, net in [("Teacher", teacher), ("Student", student)]:
            with torch.no_grad():
                y = ys.inverse_transform(net(x).numpy())
            assert np.isfinite(y).all()
            outputs[name.lower()] = y
            err = (y - data["reference"])[data["macro_mask"]]
            for label, val in zip(
                [*p["species"], "all"],
                [*np.sqrt(np.mean(err**2, axis=0)), np.sqrt(np.mean(err**2))],
            ):
                rows.append(
                    dict(
                        method=name,
                        seed=seed,
                        window="macro",
                        species=label,
                        rmse=float(val),
                        n_time_nodes=len(err),
                    )
                )
        np.savez_compressed(dest / "predictions.npz", t=t, **outputs)
    with (folder / "e_RMSE_by_run.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
