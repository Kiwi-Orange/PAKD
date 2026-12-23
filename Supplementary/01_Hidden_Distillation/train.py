"""Paired student training for S1d,e. The control reuses the full student's learning rates."""

import argparse, random, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from score import TEACHER, MM
import PAKD as pakd
from prepare_data import queries, STEM


class Batched(pakd.PAKDDataset):
    def __getitems__(self, ids):
        indices = torch.as_tensor(ids, dtype=torch.long)
        return tuple(
            a.index_select(0, indices)
            for a in (
                self.X_processed,
                self.teacher_outputs,
                self.teacher_hidden,
                self.phase_weights,
                self.gammas_raw,
            )
        )


def train(seed, out, smoke):
    torch.set_num_threads(1)
    out = out / ("smoke" if smoke else "full")
    out.mkdir(exist_ok=True, parents=True)
    raw, data = queries()
    matrix = np.load(MM / "data/kd" / (STEM + "_with_gammas_transition_matrix.npy"))
    dt = float(np.median(np.diff(np.unique(raw[1:, 0]))))
    if smoke:
        data = data[::512]
    full_rates = []
    log = []
    for arm, coef in [("full", 0.3), ("no_hidden", 0.0)]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        teacher, xs, ys = pakd.load_teacher_model(str(TEACHER), "cpu")
        x = xs.transform(data[:, :5])
        hidden = pakd.extract_teacher_hidden_representations(
            teacher, x, "cpu", hidden_layer="last"
        )
        scores = pakd.estimate_phase_timescales(matrix, dt, 7.0)
        model = pakd.create_student_model("ResidualMLP", 128, 1, 0.0)
        dim = pakd.get_model_hidden_representation(model, torch.randn(1, 5), layer="last").shape[
            1
        ]
        dataset = Batched(x, ys.transform(data[:, 5:9]), hidden, data[:, 9:], scores, 7.0)
        loader = DataLoader(
            dataset, batch_size=512, shuffle=True, num_workers=0, collate_fn=lambda x: x
        )
        loss = pakd.PAKDLoss(hidden.shape[1], dim, True, 0.7, coef, 0.01, 1.0)
        # The generic constructor normalizes both coefficients. Hold output matching fixed here.
        loss.output_weight = 0.7
        np.testing.assert_allclose(
            [loss.output_weight, loss.hidden_weight, loss.smoothness_weight], [0.7, coef, 0.01]
        )
        opt = torch.optim.Adam(
            list(model.parameters()) + list(loss.parameters()), lr=0.01, weight_decay=1e-5
        )
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", factor=0.5, patience=20)
        for k in range(2 if smoke else 300):
            if arm == "full":
                full_rates.append(opt.param_groups[0]["lr"])
            opt.param_groups[0]["lr"] = full_rates[k]
            values = pakd.train_epoch(model, loader, opt, loss, "cpu", hidden_layer="last")
            if not np.isfinite(values).all():
                raise ArithmeticError("Non-finite loss")
            schedule.step(values[0])
            log.append(
                dict(
                    arm=arm,
                    epoch=k + 1,
                    lr=full_rates[k],
                    total=values[0],
                    output=values[1],
                    hidden=values[2],
                    pair=values[3],
                )
            )
        torch.save(model.state_dict(), out / f"{seed}_{arm}.pt")
    pd.DataFrame(log).to_csv(out / f"losses_{seed}.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("_outputs/hidden"))
    p.add_argument("--smoke", action="store_true", help="Two epochs on a subsample for testing")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    a = p.parse_args()
    for seed in a.seeds:
        train(seed, a.out, a.smoke)
