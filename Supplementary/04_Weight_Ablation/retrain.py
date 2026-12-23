"""Run the paired S10 Student controls on CPU with fixed Teacher guidance."""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from sklearn.preprocessing import StandardScaler
import torch

from controls import importance, train

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / "03_Sampling_and_HMM"))


def mm_inputs(data, network, direct):
    from mm_reference import _solve

    folder = ROOT / "MMReaction"
    checkpoint = torch.load(
        folder / "models/ResidualMLP_ResidualMLP_multi_50cond_normalized_best.pt",
        map_location="cpu",
        weights_only=False,
    )
    xs, ys = checkpoint["X_scaler"], checkpoint["y_scaler"]
    teacher = network(hidden_dim=128, num_blocks=checkpoint.get("num_layers", 3), dropout=0.0)
    teacher.load_state_dict(checkpoint["model_state_dict"])
    teacher.eval()
    with np.load(folder / "data/kd/teacher_queries.npz") as q:
        contexts = np.rint(np.linspace(0, 249, 50)).astype(int)
        cols = np.rint(np.linspace(1, 4999, 1000)).astype(int)
        rows = (contexts[:, None] * 5000 + cols).ravel()
        ic = q["initial"][contexts].astype(float)
        times = q["times"][cols].astype(float)
        target = ys.transform(q["outputs"][rows].astype(float)).astype("float32")
        gamma = q["gamma"][rows - 1].astype(float)
    transition = np.load(
        folder / "data/kd/kd_complete_multiple_50_conditions_with_gammas_transition_matrix.npy"
    )
    xx = np.column_stack([np.tile(np.log10(times + 1e-12), len(ic)), np.repeat(ic, len(times), axis=0)])
    x = xs.transform(xx).astype("float32")
    with torch.no_grad():
        h = torch.cat(
            [teacher.get_hidden_representation(v) for v in torch.from_numpy(x).split(4096)]
        ).numpy()
    oracle = None
    if direct:
        labels = np.vstack([_solve(v, 1e-8, 100.0, "Radau").sol(times).T for v in ic])
        oracle = ys.transform(labels).astype("float32")
    # Evaluation condition 12 in the display set, separate from the training subset.
    shown = [654.1249525976788, 840.2088488670383, 0.0, 0.0]
    ref = pd.read_csv(data / "a_e_MM_trajectories.csv", float_precision="round_trip")
    ref = ref[ref.group == "original_hmm"].pivot(
        index="time_seconds", columns="species", values="reference"
    )
    query = np.column_stack([np.log10(ref.index.to_numpy() + 1e-12), np.tile(shown, (len(ref), 1))])
    eval_x = xs.transform(query).astype("float32")
    return (
        x,
        target,
        h,
        gamma,
        transition,
        np.tile(times, 50),
        oracle,
        eval_x,
        ref[["E", "S", "C", "P"]].to_numpy(),
        ref.index.to_numpy(),
        ys,
    )


def pollu_data(data):
    obs = np.load(ROOT / "POLLU/data/teacher/teacher_pollu_single_ic.npy")
    raw = obs[:, :21].copy()
    raw[:, 0] = np.log10(raw[:, 0] + 1e-12)
    xs = StandardScaler().fit(raw)
    ys = StandardScaler().fit(np.maximum(obs[:, 21:41], 0.0))
    ref = pd.read_csv(data / "f_POLLU_reference.csv", float_precision="round_trip")
    times = ref.time_seconds.to_numpy()
    test = np.column_stack([np.log10(times + 1e-12), np.tile(obs[0, 1:21], (len(times), 1))])
    return obs, xs, ys, xs.transform(test).astype("float32"), ref.iloc[:, 2:].to_numpy(), times


def pollu_inputs(data, network, seed):
    from pollu_reference import pollu_rhs, pollu_solver_jacobian

    obs, xs, ys, eval_x, truth, mid = pollu_data(data)
    teacher = network(hidden_dim=128, num_blocks=3, dropout=0.0)
    with np.load(HERE / f"pollu_teacher_{seed}.npz") as f:
        teacher.load_state_dict({k: torch.from_numpy(f[k]) for k in teacher.state_dict()})
        gamma, transition = f["gamma"], f["transition"]
    teacher.eval()
    times = np.logspace(-12, 4, 5000)
    ic = obs[0, 1:21]
    raw = np.column_stack([np.log10(times + 1e-12), np.tile(ic, (5000, 1))])
    x = xs.transform(raw).astype("float32")
    with torch.no_grad():
        yt = torch.cat([teacher(v) for v in torch.from_numpy(x).split(1000)]).numpy()
        h = teacher.get_hidden_representation(torch.from_numpy(x[1:])).numpy()
    y = ys.transform(np.maximum(ys.inverse_transform(yt[1:]), 0.0)).astype("float32")
    sol = solve_ivp(
        pollu_rhs,
        (times[0], times[-1]),
        ic,
        t_eval=times,
        jac=pollu_solver_jacobian,
        method="Radau",
        rtol=2e-11,
        atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    oracle = ys.transform(sol.y.T[1:]).astype("float32")
    return x[1:], y, h, gamma, transition, times[1:], oracle, eval_x, truth, mid, ys


def run(args):
    sys.path.insert(0, str(ROOT / ("MMReaction" if args.case == "mm" else "POLLU")))
    from models import ResidualMLP

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.data / "Fig_S10"
    is_mm = args.case == "mm"
    if is_mm:
        common = mm_inputs(data, ResidualMLP, "direct_truth" in args.arms)
    budget = args.budget or (10000 if is_mm else 1000)
    rows = []
    for seed in args.seeds:
        if not is_mm:
            common = pollu_inputs(data, ResidualMLP, seed)
        x, y, h, gamma, transition, times, oracle, eval_x, ref, mid, ys = common
        for arm in args.arms:
            prefix = args.out / f"{args.case}_{seed}_{arm}"
            w = None if arm == "direct_truth" else importance(times, gamma, transition, arm)
            pred = train(
                ResidualMLP,
                args.case,
                seed,
                x,
                oracle if w is None else y,
                h,
                gamma,
                w,
                eval_x,
                budget,
                prefix.with_suffix(".pt"),
            )
            prediction = (
                ys.inverse_transform(pred) if is_mm else pred.astype(float) * ys.scale_ + ys.mean_
            )
            mask = mid > 0.0001677566048949242 if is_mm else mid >= 1e-4
            np.savez_compressed(
                prefix.with_suffix(".npz"), times=mid, prediction=prediction, truth=ref, slow=mask
            )
            err = np.atleast_1d(
                np.sqrt(((prediction[mask] - ref[mask]) ** 2).mean(axis=0 if is_mm else None))
            )
            names = ["E", "S", "ES", "P"] if is_mm else ["all20pooled"]
            for name, score in zip(names, err):
                rows.append(dict(seed=seed, group=arm, species=name, slow_rmse=score, budget=budget))
            pd.DataFrame(rows).to_csv(args.out / f"{args.case}_scores.csv", index=False)
            print(prefix.name, err, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["mm", "pollu"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=[42, 142, 242], default=[42, 142, 242])
    arms = ["hmm", "log", "uniform", "direct_truth"]
    parser.add_argument("--arms", choices=arms, nargs="+", default=arms)
    parser.add_argument("--budget", type=int, help="MM updates or POLLU epochs")
    args = parser.parse_args()
    if args.budget is not None and args.budget <= 0:
        parser.error("The training budget must be positive.")
    run(args)
