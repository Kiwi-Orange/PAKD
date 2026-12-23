"""Generate the four displayed student curves in Fig. 2d without integrating an ODE."""

import argparse
from pathlib import Path

import numpy as np
import torch
from make_nature_figure import (
    STUDENT_MODEL,
    TIME_POINTS,
    generate_test_conditions,
    representative_index,
    load_checkpoint_model,
    model_predict,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enzyme", type=float, help="Initial free enzyme concentration")
    p.add_argument("--substrate", type=float, help="Initial substrate concentration")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "_outputs/mm_student.csv",
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    ic = generate_test_conditions(50)
    e, s = ic[representative_index(ic), :2]
    if a.enzyme is not None:
        e = a.enzyme
    if a.substrate is not None:
        s = a.substrate
    if not np.isfinite([e, s]).all() or min(e, s) < 0:
        p.error("Concentrations must be finite and nonnegative.")
    model, xs, ys, _ = load_checkpoint_model(STUDENT_MODEL, is_student=True)
    y = model_predict(model, xs, ys, e, s)
    a.out.parent.mkdir(exist_ok=True, parents=True)
    np.savetxt(
        a.out,
        np.column_stack([TIME_POINTS, y]),
        header="time_s,E,S,ES,P",
        comments="",
        delimiter=",",
    )
    print(f"E0={e:.6g}, S0={s:.6g}, ES0=P0=0. Saved {len(y)} display samples to {a.out}")


if __name__ == "__main__":
    main()
