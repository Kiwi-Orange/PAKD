"""Refit POLLU HMM state-count and grid controls for S8c-e and S9."""

import argparse
import contextlib
import copy
import io
from pathlib import Path
import sys

from hmmlearn.hmm import GaussianHMM
from hmmlearn.base import ConvergenceMonitor
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from threadpoolctl import threadpool_limits

from pollu_reference import reference

ROOT = Path(__file__).resolve().parents[2] / "POLLU"
sys.path.insert(0, str(ROOT))
from HMM_clustering import POLLUReactionHMMClustering
from models import ResidualMLP


class AbsoluteChangeMonitor(ConvergenceMonitor):
    """Do not mistake an arbitrary negative likelihood change for convergence."""

    @property
    def converged(self):
        return self.iter >= self.n_iter or (
            len(self.history) >= 2 and abs(self.history[-1] - self.history[-2]) < self.tol
        )


def persistent_boundary(times, probability):
    if probability[-1] < 0.5:
        return None, "no_terminal_slow_regime"
    below = np.flatnonzero(probability < 0.5)
    if not len(below):
        return None, "no_fast_to_slow_crossing"
    i = int(below[-1])
    if i == len(times) - 1 or probability[i + 1] <= probability[i]:
        return None, "no_crossing"
    fraction = (0.5 - probability[i]) / (probability[i + 1] - probability[i])
    log_boundary = np.log10(times[i]) + fraction * np.log10(times[i + 1] / times[i])
    return float(10.0**log_boundary), "identified"


def make_features(times, concentration, frozen):
    rates = np.diff(concentration, axis=0) / np.diff(times)[:, None]
    cn = (concentration[1:] - frozen["conc_min"]) / frozen["conc_range"]
    rn = rates / (float(frozen["rate_scale"]) + 1e-12)
    lt = (np.log10(times[1:] + 1e-12) - float(frozen["log_time_min"])) / (
        float(frozen["log_time_range"]) + 1e-12
    )
    key = frozen["key_species_indices"]
    raw = np.column_stack((lt, cn[:, key], rn[:, key], np.linalg.norm(rn, axis=1)))
    return raw, (raw - frozen["scaler_mean"]) / frozen["scaler_scale"]


def interpolate(times, values, query):
    return np.column_stack(
        [np.interp(np.log(query), np.log(times), values[:, k]) for k in range(values.shape[1])]
    )


def occupancy(times, gamma, lower, upper):
    # log-linear posterior interpolation, plus declared first-cell constant extension.
    inside = times[(times > lower) & (times < upper)]
    knots = np.r_[lower, inside, upper]
    values = interpolate(times, gamma, knots)
    a, b = knots[:-1], knots[1:]
    h = np.log(b / a)
    width = b - a
    log_integral = (b * h - b + a) / h
    return np.sum(values[:-1] * width[:, None] + np.diff(values, axis=0) * log_integral[:, None], axis=0)


def weights(transition, gamma, emphasis, power):
    s = -1.0 / np.log(np.clip(np.diag(transition), 1e-6, 0.9999))
    relative = s / s.max()
    relative[np.argmax(relative)] *= emphasis
    w = (gamma / (gamma.sum(1, keepdims=True) + 1e-10)) @ relative
    w /= w.mean() + 1e-8
    if power != 1:
        w = w**power
        w /= w.mean() + 1e-8
    return w, s


def fit(x, k, seed, initialization=None):
    model = GaussianHMM(
        n_components=k,
        random_state=seed,
        n_iter=1000,
        tol=1e-4,
        covariance_type="diag",
        init_params="stmc" if initialization is None else "",
    )
    if initialization is not None:
        model.startprob_, model.transmat_, model.means_, model.covars_ = copy.deepcopy(initialization)
    model.monitor_ = AbsoluteChangeMonitor(model.tol, model.n_iter, False)
    model.fit(x, lengths=[len(x)])
    change = np.diff(model.monitor_.history)[-1]
    loglike = model.score(x)
    valid = (
        abs(change) < model.tol
        and np.isfinite(loglike)
        and np.isfinite(model._covars_).all()
        and (model._covars_ > 0).all()
    )
    q = k * k - 1 + 2 * k * x.shape[1]
    return model, dict(
        valid=bool(valid),
        log_likelihood=loglike,
        final_change=change,
        bic=-2 * loglike + q * np.log(len(x)),
        iterations=model.monitor_.iter,
    )


def refit_states(args, dense, z, teacher, xs, ys):
    mid, truth, scale, boundary = reference(dense[:, 0])
    print(f"Operational boundary {boundary:.9g} s")
    np.savez_compressed(
        args.out / "reference.npz", time=mid, truth=truth, scale=scale, boundary=boundary
    )
    times = dense[1:, 0]
    records = []
    for k in range(1, args.max_k + 1):
        best = np.inf
        for seed in args.seeds:
            row = dict(K=k, seed=seed, valid=False, reference_seconds=boundary)
            try:
                model, diag = fit(z, k, seed)
                row.update(diag)
                if diag["valid"] and k <= 4:
                    gamma = model.predict_proba(z)
                    slow = gamma[times >= boundary].sum(0) >= 0.5 * gamma.sum(0)
                    if k > 1 and slow.any() and not slow.all():
                        t, status = persistent_boundary(times, gamma[:, slow].sum(1))
                        row.update(boundary_seconds=t, status=status)
                        if t is not None:
                            row["absolute_log10_error"] = abs(np.log10(t / boundary))
                    if diag["bic"] < best:
                        best = diag["bic"]
                        w, _ = weights(model.transmat_, gamma, 7.0, 7.0)
                        np.savez_compressed(
                            args.out / f"K{k}.npz",
                            gamma=gamma,
                            weight=w,
                            transition=model.transmat_,
                            hmm_seed=seed,
                        )
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                row.update(valid=False, status=str(exc))
            records.append(row)
        print(f"K={k} complete", flush=True)
        pd.DataFrame(records).to_csv(args.out / "fits.csv", index=False)

    if args.epochs:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04_Weight_Ablation"))
        from controls import train

        x = inputs(times, dense[0, 1:21], xs)
        eval_x = inputs(mid, dense[0, 1:21], xs)
        y = ys.transform(dense[1:, 21:]).astype(np.float32)
        with torch.no_grad():
            h = teacher.get_hidden_representation(torch.from_numpy(x)).numpy()
        scores = []
        for k in range(1, min(args.max_k, 4) + 1):
            with np.load(args.out / f"K{k}.npz") as guide:
                for seed in args.student_seeds:
                    prediction = train(
                        ResidualMLP,
                        "states",
                        seed,
                        x,
                        y,
                        h,
                        guide["gamma"],
                        guide["weight"],
                        eval_x,
                        args.epochs,
                        args.out / f"K{k}_{seed}.pt",
                    )
                    error = (prediction.astype(float) * ys.scale_ + ys.mean_ - truth) / scale
                    scores.append(
                        dict(K=k, seed=seed, primary_nrmse=np.sqrt((error[mid >= 1e-4] ** 2).mean()))
                    )
                    pd.DataFrame(scores).to_csv(args.out / "students.csv", index=False)


def inputs(times, ic, xs):
    raw = np.column_stack([np.log10(times + 1e-12), np.tile(ic, (len(times), 1))])
    return xs.transform(raw).astype(np.float32)


def refit_grids(args, dense, scaler, key, teacher, xs, ys):
    t, y = dense[:, 0], dense[:, 21:]
    rates = np.diff(y, axis=0) / np.diff(t)[:, None]
    lt = np.log10(t[1:] + 1e-12)
    frozen = dict(
        key_species_indices=key,
        conc_min=y.min(0),
        conc_range=np.where(np.ptp(y, axis=0) == 0, 1, np.ptp(y, axis=0)),
        rate_scale=max(np.abs(rates[:100]).mean(), 1e-12),
        log_time_min=lt.min(),
        log_time_range=np.ptp(lt),
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_,
    )
    common = np.geomspace(1e-7, 1e-3, 4001)
    info = pd.read_csv(args.data / "Fig_S9/grid_panels.csv")
    grids = {}
    for row in info.itertuples():
        times = np.geomspace(row.t_start_seconds, row.t_end_seconds, row.n_points)
        x = inputs(times, dense[0, 1:21], xs)
        with torch.no_grad():
            prediction = ys.inverse_transform(teacher(torch.from_numpy(x)).numpy())
        _, z = make_features(times, np.maximum(prediction, 0.0).astype(float), frozen)
        grids[row.grid_id] = times, z
    base = grids["n5000"][1]
    rows = []
    for seed in args.seeds:
        initial = GaussianHMM(n_components=2, random_state=seed, covariance_type="diag")
        initial._init(base, [len(base)])
        init = (initial.startprob_, initial.transmat_, initial.means_, initial._covars_)
        for name, (times, x) in grids.items():
            model, diag = fit(x, 2, seed, init)
            ft = times[1:]
            gamma = model.predict_proba(x)
            late = int(np.argmax((gamma.T @ np.log10(ft)) / gamma.sum(0)))
            q = gamma[:, late]
            boundary, status = persistent_boundary(ft, q)
            if q[0] >= 0.5 or late != np.argmax(gamma[-1]):
                boundary, status = None, "ambiguous_early_or_late_state"
            durations = occupancy(ft, gamma, common[0], common[-1])
            w, _ = weights(model.transmat_, gamma, 7.0, 7.0)
            states = model.predict(x)
            changes = np.flatnonzero(np.diff(states)) + 1
            start = times[0] if not len(changes) else np.sqrt(ft[changes[-1] - 1] * ft[changes[-1]])
            rows.append(
                dict(
                    grid_id=name,
                    seed=seed,
                    status=status,
                    transition_time=boundary,
                    early_occupancy_common=durations[1 - late],
                    terminal_right_censored=True,
                    terminal_observed_duration=times[-1] - start,
                    **diag,
                )
            )
            np.savez_compressed(
                args.out / f"{name}_{seed}.npz",
                times=ft,
                gamma=gamma,
                weights=w,
                transition=model.transmat_,
                common=common,
                common_weights=interpolate(ft, w[:, None], common)[:, 0],
            )
    pd.DataFrame(rows).to_csv(args.out / "grid_fits.csv", index=False)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    dense = np.load(ROOT / "data/teacher/teacher_high_res_1cond_5000times.npy")
    with contextlib.redirect_stdout(io.StringIO()):
        raw, meta = POLLUReactionHMMClustering().prepare_features(dense)
    assert raw.shape == (4999, 22)
    scaler = StandardScaler().fit(raw)
    checkpoint = torch.load(
        ROOT / "models/ResidualMLP_pollu_1cond_best.pt", map_location="cpu", weights_only=False
    )
    teacher = ResidualMLP(input_size=21, output_size=20, hidden_dim=128, num_blocks=3, dropout=0.0)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.eval()
    models = teacher, checkpoint["X_scaler"], checkpoint["y_scaler"]
    if args.study == "states":
        refit_states(args, dense, scaler.transform(raw), *models)
    else:
        refit_grids(args, dense, scaler, meta["key_species_idx"], *models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["states", "grids"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--max-k", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--epochs", type=int, default=0, help="Optional Student refits for states. Use 1000 for S8d."
    )
    parser.add_argument("--student-seeds", type=int, nargs="+", default=[42, 142, 242])
    args = parser.parse_args()
    if args.epochs < 0:
        parser.error("The training budget must be nonnegative.")
    if args.seeds is None:
        args.seeds = [42 + 100 * i for i in range(10 if args.study == "states" else 3)]
    with threadpool_limits(limits=1):
        run(args)
