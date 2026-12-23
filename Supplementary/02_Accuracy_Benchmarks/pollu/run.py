"""Train and evaluate POLLU networks for Table 2, or check archived scores."""

from pathlib import Path
import argparse
import contextlib
import sys
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
import torch
from threadpoolctl import threadpool_limits

SUPP = Path(__file__).resolve().parents[2]
for directory in (SUPP / "04_Weight_Ablation", SUPP / "03_Sampling_and_HMM", SUPP.parent / "POLLU"):
    sys.path.insert(0, str(directory))
from retrain import pollu_data
from controls import train, importance
from pollu_reference import pollu_rhs, pollu_solver_jacobian
from HMM_clustering import POLLUReactionHMMClustering
from models import ResidualMLP


def teacher_fit(seed, obs, xs, ys, epochs, out):
    torch.manual_seed(seed)
    x = obs[:, :21].copy()
    x[:, 0] = np.log10(x[:, 0] + 1e-12)
    x = torch.from_numpy(xs.transform(x).astype("float32"))
    y = torch.from_numpy(ys.transform(np.maximum(obs[:, 21:41], 0.0)).astype("float32"))
    model = ResidualMLP(hidden_dim=128, num_blocks=3, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=50)
    generator = torch.Generator().manual_seed(seed + 10000)
    best, history = np.inf, []
    for epoch in range(epochs):
        total = 0.0
        for ids in torch.randperm(len(x), generator=generator).split(64):
            opt.zero_grad(set_to_none=True)
            loss = ((model(x[ids]) - y[ids]) ** 2).mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite Teacher loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(ids)
        total /= len(x)
        history.append(total)
        if total < best:
            best, best_epoch = total, epoch
            state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        scheduler.step(total)
        if epoch - best_epoch >= 500:
            break
    model.load_state_dict(state)
    model.eval()
    torch.save(
        dict(model_state_dict=state, best_epoch=best_epoch + 1, loss=history, seed=seed),
        out / f"teacher_{seed}.pt",
    )
    return model


def guidance(model, seed, ic, xs, ys, out):
    times = np.logspace(-12, 4, 5000)
    initial = np.tile(ic, (len(times), 1))
    x = xs.transform(np.column_stack([np.log10(times + 1e-12), initial])).astype("float32")
    with torch.no_grad():
        raw = torch.cat([model(v) for v in torch.from_numpy(x).split(1000)]).numpy()
        hidden = model.get_hidden_representation(torch.from_numpy(x[1:])).numpy()
    physical = np.maximum(ys.inverse_transform(raw), 0.0)
    dense = np.column_stack([times, initial, physical])
    hmm = POLLUReactionHMMClustering(n_components=2, random_state=seed)
    with (out / f"hmm_{seed}.log").open("w") as log, contextlib.redirect_stdout(log):
        _, _, z, _, _, lengths = hmm.fit_hmm(dense, n_key_species=10, use_gmm_init=True)
        if z is None:
            raise RuntimeError("HMM fitting failed")
        gamma = hmm.model.predict_proba(z, lengths=lengths)
    assert gamma.shape == (4999, 2)
    np.testing.assert_allclose(gamma.sum(1), 1.0, rtol=0.0, atol=1e-8)
    transition = hmm.model.transmat_
    w = importance(times[1:], gamma, transition, "hmm")
    np.savez_compressed(
        out / f"guidance_{seed}.npz",
        gamma=gamma,
        transition=transition,
        weights=w,
        times=times[1:],
        x_mean=xs.mean_,
        x_scale=xs.scale_,
        y_mean=ys.mean_,
        y_scale=ys.scale_,
    )
    return x[1:], ys.transform(physical[1:]).astype("float32"), hidden, gamma, w


def check_reference(times, truth, obs):
    scales = obs[:, 21:41].std(0)
    for method in ("Radau", "BDF"):
        solve = solve_ivp(
            pollu_rhs,
            (1e-12, 1e4),
            obs[0, 1:21],
            t_eval=times,
            jac=pollu_solver_jacobian,
            method=method,
            rtol=2e-11,
            atol=1e-10,
        )
        if not solve.success:
            raise RuntimeError(solve.message)
        if np.max(np.abs(solve.y.T - truth) / scales) > 1e-6:
            raise RuntimeError(f"{method} disagrees with the midpoint reference")


def verify(data, out):
    table = pd.read_csv(data / "Tables/Table_2_RMSE.csv")
    individual = pd.read_csv(data / "Tables/Table_2_RMSE_by_seed.csv")
    table = table[table.study_case == "POLLU"].set_index("canonical_method")
    individual = individual[individual.study_case == "POLLU"]
    assert table.loc["qssa", "status"] == "no_validated_full_interval"
    assert table.loc["qssa", ["macro_rmse_mean", "full_rmse_mean"]].isna().all()
    means = []
    for group in ["teacher", "student"]:
        rows = individual[individual.canonical_method == group]
        assert sorted(rows.seed.astype(int)) == [42, 142, 242]
        for window in ["macro", "full"]:
            col = window + "_rmse"
            mean, sd = rows[col].mean(), rows[col].std()
            np.testing.assert_allclose(
                [mean, sd], [table.loc[group, col + "_mean"], table.loc[group, col + "_sd"]]
            )
            means.append(dict(group=group, window=window, mean=mean, sample_SD=sd))
    pd.DataFrame(means).to_csv(out / "pollu_archived.csv", index=False)
    print("Verified Table 2 POLLU scores.")


def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.out.mkdir(parents=True, exist_ok=True)
    verify(args.data, args.out)
    if not args.train:
        return
    obs, xs, ys, eval_x, truth, times = pollu_data(args.data / "Fig_S10")
    check_reference(times, truth, obs)
    mask = times >= 1e-4
    rows = []
    for seed in args.seeds:
        teacher = teacher_fit(seed, obs, xs, ys, args.teacher_epochs, args.out)
        features = guidance(teacher, seed, obs[0, 1:21], xs, ys, args.out)
        student_pred = train(
            ResidualMLP,
            "table",
            seed,
            *features,
            eval_x,
            args.student_epochs,
            args.out / f"student_{seed}.pt",
        )
        with torch.no_grad():
            teacher_pred = teacher(torch.from_numpy(eval_x)).numpy()
        for name, pred in [("teacher", teacher_pred), ("student", student_pred)]:
            prediction = pred.astype(float) * ys.scale_ + ys.mean_
            np.savez_compressed(args.out / f"{name}_{seed}.npz", times=times, prediction=prediction)
            sq = (prediction - truth) ** 2
            rows.append(
                dict(
                    seed=seed,
                    method=name,
                    macro_rmse=np.sqrt(sq[mask].mean()),
                    full_rmse=np.sqrt(sq.mean()),
                )
            )
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(args.out / "pollu_retrained.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 142, 242])
    parser.add_argument("--teacher-epochs", type=int, default=2500)
    parser.add_argument("--student-epochs", type=int, default=1000)
    args = parser.parse_args()
    if min(args.teacher_epochs, args.student_epochs) < 1:
        parser.error("Training budgets must be positive.")
    with threadpool_limits(limits=1):
        run(args)
