"""Read out the frozen MM features and product concentrations in Fig. S1d,e."""

from pathlib import Path
import sys, argparse
import torch
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MM = HERE.parents[1] / "MMReaction"
TEACHER = MM / "models/ResidualMLP_ResidualMLP_multi_50cond_normalized_best.pt"
sys.path.insert(0, str(MM))
from models import ResidualMLP


def make_inputs(ic, t, cut, scaler):
    idx, j = np.nonzero(t[None, :] > cut[:, None])
    x = np.column_stack([np.log10(t[j] + 1e-12), ic[idx]])
    counts = np.bincount(idx, minlength=len(ic))
    if not counts.all():
        raise ValueError("Empty slow window")
    points = torch.from_numpy(scaler.transform(x).astype("float32"))
    return points, idx, j, counts


def aggregate(errors, ids, counts):
    return np.bincount(ids, weights=errors) / counts


@torch.no_grad()
def features(model, points):
    return np.concatenate(
        [model.get_hidden_representation(x).numpy() for x in points.split(4096)]
    )


@torch.no_grad()
def product_errors(model, scalers, ic, t, cut, truth):
    # Preserve the original 4096-row batches before applying the slow-window mask.
    time = np.tile(np.log10(t + 1e-12), len(ic))
    rows = np.column_stack([time, np.repeat(ic, len(t), axis=0)])
    x = torch.from_numpy(scalers["X_scaler"].transform(rows).astype("float32"))
    y = np.concatenate([model(v).numpy() for v in x.split(4096)])
    product = scalers["y_scaler"].inverse_transform(y)[:, 3].reshape(truth.shape)
    mask = t[None, :] > cut[:, None]
    return np.sqrt(np.mean((((product - truth) ** 2 * mask).sum(axis=1)) / mask.sum(axis=1)))


def score(weights, out, seeds):
    torch.set_num_threads(1)
    ck = torch.load(TEACHER, map_location="cpu", weights_only=False)
    teacher = ResidualMLP(hidden_dim=128, num_blocks=3, dropout=0.0)
    teacher.load_state_dict(ck["model_state_dict"])
    teacher.eval()
    dataset = np.load(HERE / "inputs/windows.npz")
    table = np.load(HERE.parent / "02_Accuracy_Benchmarks/mm/eval_common.npz")
    xt, ti, _, tn = make_inputs(
        dataset["fit_ic"], dataset["fit_t"], dataset["fit_cut"], ck["X_scaler"]
    )
    x, idx, _, counts = make_inputs(dataset["ic"], dataset["t"], dataset["cut"], ck["X_scaler"])
    wt = 1.0 / (len(tn) * tn[ti])
    target = features(teacher, xt)
    z = features(teacher, x)
    mean = wt @ target
    baseline = aggregate(((z - mean) ** 2).mean(axis=1), idx, counts).mean()
    result = []
    for seed in seeds:
        for arm in ("full", "no_hidden"):
            student = ResidualMLP(hidden_dim=128, num_blocks=1, dropout=0.0)
            student.load_state_dict(
                torch.load(weights / f"{seed}_{arm}.pt", weights_only=True, map_location="cpu")
            )
            student.eval()
            train = features(student, xt).astype(float)
            center = wt @ train
            sd = np.sqrt(wt @ ((train - center) ** 2))
            sd[sd == 0] = 1.0
            design = (train - center) / sd
            gram = design.T @ (wt[:, None] * design)
            slopes = np.linalg.solve(
                gram + 1e-6 * np.eye(design.shape[1]), design.T @ (wt[:, None] * (target - mean))
            )
            preds = (features(student, x) - center) / sd @ slopes + mean
            num = aggregate(((preds - z) ** 2).mean(axis=1), idx, counts).mean()
            result.append(
                dict(
                    seed=seed,
                    arm=arm,
                    feature_percent=100 * np.sqrt(num / baseline),
                    product_new=product_errors(
                        student, ck, dataset["ic"], dataset["t"], dataset["cut"], dataset["p"]
                    ),
                    product_table=product_errors(
                        student,
                        ck,
                        table["conditions"],
                        table["times"],
                        table["boundary_times"][:, 1],
                        table["reference"][:, :, 3],
                    ),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    rows = pd.DataFrame(result)
    rows.to_csv(out / "checkpoint_scores.csv", index=False)
    print(rows.to_string(index=False))
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("_outputs/hidden"))
    p.add_argument("--weights", type=Path, default=HERE / "inputs")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = p.parse_args()
    score(a.weights, a.out, a.seeds)
