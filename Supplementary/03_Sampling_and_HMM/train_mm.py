"""Refit the paired MM Teacher, HMM and Students for S8a,b on CPU."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from hmmlearn.hmm import GaussianHMM
from hmmlearn.base import ConvergenceMonitor
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "MMReaction"))
from HMM_clustering import MMReactionHMMClustering
from models import ResidualMLP


class AbsoluteChangeMonitor(ConvergenceMonitor):
    """Do not treat a large negative likelihood change as convergence.

    The default covariance prior makes this a regularized EM fit, whose
    unpenalized log likelihood need not increase at every update. Require an
    actually small absolute change; retain the same emissions and priors.
    """

    @property
    def converged(self):
        return self.iter >= self.n_iter or (
            len(self.history) >= 2 and abs(self.history[-1] - self.history[-2]) < self.tol
        )


def save_json(path, value):
    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(type(obj).__name__)

    path.write_text(json.dumps(value, indent=2, default=convert, allow_nan=False) + "\n")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs_for(times, conditions):
    c, n = len(conditions), len(times)
    x = np.empty((c, n, 5), dtype=np.float64)
    x[:, :, 0] = np.log10(times[None, :] + 1e-12)
    x[:, :, 1:] = conditions[:, None, :]
    return x.reshape(-1, 5)


def forward_numpy(model, x, with_hidden=False, batch=4096):
    model.eval()
    outputs, hidden = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            h = model.get_hidden_representation(torch.as_tensor(x[i : i + batch], dtype=torch.float32))
            outputs.append(model.output_proj(h).numpy())
            if with_hidden:
                hidden.append(h.numpy())
    y = np.concatenate(outputs)
    return (y, np.concatenate(hidden)) if with_hidden else y


def schedule_lr(optimizer, step, steps, initial, final):
    lr = final + 0.5 * (initial - final) * (1 + np.cos(np.pi * step / max(steps - 1, 1)))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def train_teacher(args, out, x, y, xs, ys):
    path = out / "teacher_sparse.pt"
    torch.manual_seed(args.teacher_seed)
    model = ResidualMLP(hidden_dim=128, num_blocks=3)
    if path.exists():
        model.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=False)["model_state_dict"]
        )
        print("Reusing completed sparse-trained teacher.", flush=True)
        return model
    tx = torch.tensor(x, dtype=torch.float32)
    ty = torch.tensor(y, dtype=torch.float32)
    species_weights = torch.tensor([1.0, 1.0, 1.0, args.teacher_p_weight])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    generator = torch.Generator().manual_seed(args.teacher_seed + 1000)
    history, start = [], time.monotonic()
    for step in range(args.teacher_steps):
        idx = torch.randint(len(tx), (args.batch_size,), generator=generator)
        lr = schedule_lr(optimizer, step, args.teacher_steps, 1e-3, 1e-5)
        optimizer.zero_grad(set_to_none=True)
        loss = ((model(tx[idx]) - ty[idx]).square() * species_weights).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 2000 == 0 or step + 1 == args.teacher_steps:
            with torch.no_grad():
                full_pred = model(tx)
                mse = (full_pred - ty).square().mean().item()
                weighted = ((full_pred - ty).square() * species_weights).mean().item()
            history.append({"step": step + 1, "weighted_mse": weighted, "nrmse": mse**0.5, "lr": lr})
            print(
                f"Teacher {step+1}/{args.teacher_steps}: observed NRMSE={mse**0.5:.6g}, elapsed={time.monotonic()-start:.1f}s",
                flush=True,
            )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "X_scaler": xs,
            "y_scaler": ys,
            "model_type": "ResidualMLP",
            "hidden_dim": 128,
            "num_layers": 3,
            "training_steps": args.teacher_steps,
            "seed": args.teacher_seed,
            "training_history": history,
        },
        path,
    )
    save_json(out / "teacher_history.json", history)
    return model


def infer_phases(times, conditions, teacher_y, seed, out, name):
    """Use existing 9 features and correction, fixing sequence/state bookkeeping."""
    helper = MMReactionHMMClustering(n_components=2, random_state=seed)
    features, phase_times, lengths = [], [], []
    with contextlib.redirect_stdout(io.StringIO()):
        for ic, y in zip(conditions, teacher_y):
            raw = np.column_stack([times, np.tile(ic, (len(times), 1)), y])
            f, conservation = helper.prepare_features(raw)
            if not np.isfinite(f).all():
                raise ValueError("Non-finite HMM features; no silent fallback allowed")
            features.append(f)
            phase_times.append(conservation["time"])
            lengths.append(len(f))
    feature_array = np.concatenate(features)
    all_times = np.concatenate(phase_times)
    scaler = StandardScaler().fit(feature_array)
    z = scaler.transform(feature_array)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=seed, n_init=1)
    gmm.fit(z)
    model = GaussianHMM(
        n_components=2,
        covariance_type="diag",
        random_state=seed,
        n_iter=300,
        tol=1e-4,
        init_params="s",
        params="stmc",
    )
    model.monitor_ = AbsoluteChangeMonitor(model.tol, model.n_iter, False)
    model.means_ = gmm.means_.copy()
    model.covars_ = np.maximum(np.diagonal(gmm.covariances_, axis1=1, axis2=2).copy(), 1e-6)
    model.transmat_ = np.array([[0.99, 0.01], [0.01, 0.99]])
    model.fit(z, lengths=lengths)
    history = list(model.monitor_.history)
    likelihood_change = history[-1] - history[-2] if len(history) >= 2 else float("inf")
    if not np.isfinite(likelihood_change) or abs(likelihood_change) >= model.tol:
        raise RuntimeError(f"HMM failed absolute-change convergence: {name}, change={likelihood_change}")
    if not np.isfinite(model.transmat_).all():
        raise RuntimeError("HMM transition matrix is invalid")
    labels = model.predict(z, lengths=lengths)
    posterior = model.predict_proba(z, lengths=lengths)
    chars = {}
    for k in range(2):
        mask = labels == k
        if not mask.any():
            raise RuntimeError("HMM collapsed to a single occupied state")
        dwell = helper.calculate_dwell_times_with_sequences(labels, k, lengths)
        chars[k] = {
            "avg_time": float(all_times[mask].mean()),
            "avg_velocity_norm": float(z[mask, -2].mean()),
            "avg_dwell_time": float(np.mean(dwell)),
            "phase_fraction": float(mask.mean()),
            "count": int(mask.sum()),
        }
    with contextlib.redirect_stdout(io.StringIO()):
        mapping = helper.robust_phase_labeling(chars)
    permutation = np.array([next(k for k in mapping if mapping[k] == new) for new in range(2)])
    mapped_labels = np.array([mapping[int(k)] for k in labels])
    posterior = posterior[:, permutation]
    transition = model.transmat_[np.ix_(permutation, permutation)]
    corrected = helper.correct_early_time_mislabeling(mapped_labels, {"time": all_times}, lengths)
    changed = corrected != mapped_labels
    posterior[changed] = 0.01
    posterior[np.flatnonzero(changed), corrected[changed]] = 0.99
    # Restore the missing first point of each independently differentiated sequence.
    post = posterior.reshape(len(conditions), len(times) - 1, 2)
    gamma = np.concatenate([post[:, :1], post], axis=1)
    assert np.allclose(gamma.sum(-1), 1.0)
    dt = np.median(np.diff(times))
    raw_tau = -dt / np.log(np.clip(np.diag(transition), 1e-6, 0.9999))
    # Retain the original code's persistence-based weighting, not a claim of
    # physical lifetimes on an irregular grid.
    tau = raw_tau / raw_tau.max()
    tau[np.argmax(tau)] *= 7.0
    weights = gamma @ tau
    weights /= weights.mean() + 1e-8
    weights = weights**7.0
    weights /= weights.mean() + 1e-8
    assert np.isfinite(weights).all() and abs(weights.mean() - 1) < 1e-6
    transition_times = []
    for row in gamma:
        idx = np.flatnonzero(row[:, 1] >= 0.5)
        transition_times.append(float(times[idx[0]]) if len(idx) else None)
    info = {
        "n_time_points": len(times),
        "n_sequences": len(conditions),
        "n_hmm_rows": len(z),
        "sequence_lengths": lengths,
        "state_permutation_fast_slow": permutation,
        "transition_matrix": transition,
        "median_dt": dt,
        "legacy_persistence_times": raw_tau,
        "emphasized_normalized_persistence": tau,
        "power": 7,
        "emphasis": 7,
        "corrected_points": int(changed.sum()),
        "phase_characteristics_before_permutation": chars,
        "first_slow_posterior_crossing": transition_times,
        "log_likelihood_history": list(model.monitor_.history),
        "hmm_iterations": model.monitor_.iter,
        "hmm_absolute_change_converged": True,
        "hmm_final_likelihood_change": likelihood_change,
        "hmm_max_iterations": model.n_iter,
        "min_weight": weights.min(),
        "max_weight": weights.max(),
        "weight_effective_sample_size": float(weights.sum() ** 2 / np.sum(weights**2)),
    }
    np.savez_compressed(
        out / f"hmm_{name}.npz",
        times=times,
        gammas=gamma,
        weights=weights,
        transition_matrix=transition,
        features_mean=scaler.mean_,
        features_scale=scaler.scale_,
    )
    save_json(out / f"hmm_{name}.json", info)
    print(
        f"{name}: HMM A={transition.tolist()}, weights=[{weights.min():.3g},{weights.max():.3g}], corrections={changed.sum()}",
        flush=True,
    )
    return gamma.astype(np.float32), weights.astype(np.float32)


def prepare_group(args, out, name, times, conditions, teacher, xs, ys, anchor_indices):
    x = xs.transform(inputs_for(times, conditions)).astype(np.float32)
    y_norm, hidden = forward_numpy(teacher, x, with_hidden=True)
    raw_y = np.maximum(ys.inverse_transform(y_norm), 0.0)
    targets = ys.transform(raw_y).astype(np.float32)
    gamma, weights = infer_phases(
        times, conditions, raw_y.reshape(len(conditions), len(times), 4), args.hmm_seed, out, name
    )
    anchors = np.arange(len(conditions))[:, None] * len(times) + anchor_indices[None, :]
    anchor_gamma = gamma[:, anchor_indices, :]
    return {
        "name": name,
        "n": len(times),
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(targets),
        "hidden": torch.from_numpy(hidden),
        "weight": torch.from_numpy(weights.reshape(-1)),
        "anchor_x": torch.from_numpy(x[anchors.reshape(-1)]),
        "anchor_gamma": torch.from_numpy(anchor_gamma.reshape(-1, 2)),
    }


def train_student(args, out, group, seed, n_conditions, n_anchors, teacher_path):
    name = group["name"]
    path = out / f"student_{name}_seed{seed}.pt"
    torch.manual_seed(seed)
    model = ResidualMLP(hidden_dim=128, num_blocks=1)
    projection = nn.Linear(128, 128)
    initial_hash = hashlib.sha256(
        b"".join(
            p.detach().numpy().tobytes()
            for p in list(model.parameters()) + list(projection.parameters())
        )
    ).hexdigest()
    if path.exists():
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Reusing completed {name}, seed {seed}.", flush=True)
        return model
    opt = torch.optim.Adam(
        list(model.parameters()) + list(projection.parameters()), lr=0.01, weight_decay=1e-5
    )
    rng = torch.Generator().manual_seed(seed + 10000)
    anchor_entropy = -(group["anchor_gamma"] * (group["anchor_gamma"] + 1e-10).log()).sum(1) / np.log(2)
    history, started = [], time.monotonic()
    running = np.zeros(4)
    for step in range(args.student_steps):
        # Paired seeds receive the same ICs and time quantiles across query grids.
        cond = torch.randint(n_conditions, (args.batch_size,), generator=rng)
        quantile = torch.rand(args.batch_size, generator=rng)
        idx = cond * group["n"] + (quantile * group["n"]).long()
        lr = schedule_lr(opt, step, args.student_steps, 0.01, 1e-5)
        opt.zero_grad(set_to_none=True)
        h = model.get_hidden_representation(group["x"][idx])
        y = model.output_proj(h)
        output_loss = ((y - group["y"][idx]).square().mean(1) * group["weight"][idx]).mean()
        hidden_loss = (
            (projection(h) - group["hidden"][idx]).square().mean(1) * group["weight"][idx]
        ).mean()
        # Use identical physical pairs from the ten observed times for all
        # groups; never regularize shuffled or cross-trajectory neighbours.
        ac = torch.randint(n_conditions, (args.smooth_pairs,), generator=rng)
        at = torch.randint(n_anchors - 1, (args.smooth_pairs,), generator=rng)
        left = ac * n_anchors + at
        right = left + 1
        pair_pred = model(group["anchor_x"][torch.cat([left, right])])
        delta = pair_pred[args.smooth_pairs :] - pair_pred[: args.smooth_pairs]
        smooth = (0.5 * (anchor_entropy[left] + anchor_entropy[right]) * delta.norm(dim=1)).mean()
        loss = 0.7 * output_loss + 0.3 * hidden_loss + 0.01 * smooth
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss: {name}, seed={seed}, step={step}")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += [loss.item(), output_loss.item(), hidden_loss.item(), smooth.item()]
        if (step + 1) % 1000 == 0 or step + 1 == args.student_steps:
            window = 1000 if (step + 1) % 1000 == 0 else (step + 1) % 1000
            vals = running / window
            history.append(
                dict(
                    step=step + 1,
                    loss=vals[0],
                    output_loss=vals[1],
                    hidden_loss=vals[2],
                    smoothness=vals[3],
                    lr=lr,
                )
            )
            running[:] = 0
            print(
                f"{name} seed={seed}, {step+1}/{args.student_steps}: loss={vals[0]:.6g}, elapsed={time.monotonic()-started:.1f}s",
                flush=True,
            )
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "projection_state_dict": projection.state_dict(),
            "model_type": "ResidualMLP",
            "hidden_dim": 128,
            "num_blocks": 1,
            "seed": seed,
            "initial_student_projection_sha256": initial_hash,
            "teacher_path": teacher_path.name,
            "teacher_sha256": sha256(teacher_path),
            "optimizer_steps": args.student_steps,
            "history": history,
        },
        path,
    )
    save_json(out / f"history_{name}_seed{seed}.json", history)
    return model


def run(args):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.teacher_seed = args.hmm_seed = 42 + 100 * (args.repeat - 1)
    args.teacher_p_weight = 10000.0
    args.batch_size, args.smooth_pairs = 512, 128
    root = args.out / f"repeat_{args.repeat:02d}"
    root.mkdir(parents=True, exist_ok=False)

    def read(name):
        return pd.read_csv(args.data / "Fig_S8" / name, float_precision="round_trip")

    conditions = read("a_b_initial_conditions.csv").sort_values("condition_index")
    ic = conditions[["E0", "S0", "ES0", "P0"]].to_numpy()
    obs = read("a_b_observations.csv").sort_values(["condition_index", "time_seconds"])
    anchors = obs.time_seconds.unique()
    species = ["E", "S", "ES", "P"]
    x, y = inputs_for(anchors, ic), obs[species].to_numpy()
    xs, ys = StandardScaler().fit(x), StandardScaler().fit(y)
    teacher = train_teacher(
        args, root, xs.transform(x).astype(np.float32), ys.transform(y).astype(np.float32), xs, ys
    )
    grids = read("a_b_query_grids.csv")
    ref = read("a_evaluation_reference.csv").sort_values(["condition_index", "time_seconds"])
    eval_x = xs.transform(inputs_for(ref.time_seconds.unique(), ic)).astype(np.float32)
    truth = ref[species].to_numpy().reshape(50, -1, 4)
    keep = ref.after_boundary.to_numpy().reshape(50, -1)
    scales = read("a_evaluation_scales.csv")[species].to_numpy()[0]

    def evaluate(model):
        pred = ys.inverse_transform(forward_numpy(model, eval_x)).reshape(truth.shape)
        errors = ((pred - truth) / scales) ** 2
        return np.array([np.sqrt(e[mask].mean()) for e, mask in zip(errors, keep)])

    teacher_err = evaluate(teacher)
    rows = []
    for m in args.queries:
        times = grids.loc[grids.m == m, "time_seconds"].to_numpy()
        indices = np.searchsorted(times, anchors)
        np.testing.assert_array_equal(times[indices], anchors)
        case = root / f"M{m}"
        case.mkdir()
        group = prepare_group(args, case, "teacher", times, ic, teacher, xs, ys, indices)
        group["name"] = "dense"
        student = train_student(args, case, group, 11 * args.repeat, 50, 10, root / "teacher_sparse.pt")
        student_err = evaluate(student)
        with np.load(case / "hmm_teacher.npz") as archive:
            crossing = archive["gammas"][:, :, 1] >= 0.5
        t_hat = np.where(crossing.any(1), times[crossing.argmax(1)], np.nan)
        errors = abs(np.log10(t_hat / conditions.slow_boundary_seconds.to_numpy()))
        rows.append(
            pd.DataFrame(
                dict(
                    m=m,
                    repeat=args.repeat,
                    condition_index=conditions.condition_index,
                    teacher_nrmse=teacher_err,
                    student_nrmse=student_err,
                    t_hat=t_hat,
                    abs_log10_error=errors,
                )
            )
        )
        pd.concat(rows).to_csv(root / "per_condition.csv", index=False)
        print(
            f"M={m}, Student NRMSE={np.sqrt((student_err**2).mean()):.6g}, "
            f"mean boundary error={errors.mean():.6g}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--repeat", type=int, choices=range(1, 11), default=1)
    parser.add_argument(
        "--queries",
        type=int,
        nargs="+",
        choices=[10, 20, 50, 100, 200, 1000],
        default=[10, 20, 50, 100, 200, 1000],
    )
    parser.add_argument("--teacher-steps", type=int, default=60000)
    parser.add_argument("--student-steps", type=int, default=20000)
    args = parser.parse_args()
    if min(args.teacher_steps, args.student_steps) < 1:
        parser.error("Training budgets must be positive.")
    with threadpool_limits(limits=2):
        run(args)
