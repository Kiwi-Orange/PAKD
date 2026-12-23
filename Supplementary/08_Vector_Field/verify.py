"""Smoke-test the separate explicit MM field using the saved teacher queries."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from train import prepare, train_one
from evaluate import (
    T0,
    T1,
    CONDITIONS,
    MACRO_START,
    IndependentRateNet,
    error_metrics,
    grid_midpoints,
    integrate,
    normalized_species,
    physical_jac,
    physical_rhs,
    spectrum,
)


def solve(rhs, jac, times, et, st, method):
    info, z, _, _ = integrate(rhs, jac, method, times, et, st, 1e-8, atol=1e-11)
    assert info["status"] == "success", info
    assert info["accepted_steps"] > 0 and info["nfev"] > 0
    assert np.isfinite(z).all()
    return z


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        help="Accepted for the common interface. Input is bundled under MMReaction.",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    et, st = CONDITIONS[0]
    times = grid_midpoints(T0, T1, count=251)
    truth = solve(physical_rhs, physical_jac, times, et, st, "Radau")
    check = solve(physical_rhs, physical_jac, times, et, st, "BDF")
    np.testing.assert_allclose(check, truth, rtol=0, atol=1e-6)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    fig.suptitle("Functional test · five updates per field · one initial condition")
    summary = {
        "purpose": "functional test",
        "updates": 5,
        "seed": 42,
        "totals": [et, st],
        "errors": {},
    }
    with TemporaryDirectory(dir=args.out) as tmp:
        folder = Path(tmp)
        hp = prepare(folder, smoke=True)
        meta = [train_one((folder, arm, 42)) for arm in hp["arms"]]
        assert meta[0]["initial_state_sha256"] == meta[1]["initial_state_sha256"]
        assert (
            meta[0]["all_batch_indices_sha256"] == meta[1]["all_batch_indices_sha256"]
        )
        trajectories = {"Physical": truth}
        for entry in meta:
            net = IndependentRateNet(folder / entry["checkpoint"])
            assert net.parameter_count == 898
            for z in truth[::50]:
                u = torch.tensor(z, dtype=torch.float64)
                expected = torch.autograd.functional.jacobian(
                    lambda x: net.torch_rhs(x, et, st), u
                )
                np.testing.assert_allclose(
                    net.jac(z, et, st), expected.numpy(), rtol=1e-9, atol=1e-8
                )
            pred = solve(net.rhs, net.jac, times, et, st, "Radau")
            values = normalized_species(pred, et, st)
            np.testing.assert_allclose(
                values[:, 0] + min(et, st) * values[:, 2] / et, 1
            )
            np.testing.assert_allclose(
                values[:, 1] + min(et, st) * values[:, 2] / st + values[:, 3], 1
            )
            _, eigen, _, _ = spectrum(net.jac, pred, et, st)
            assert np.isfinite(eigen).all()
            errors = error_metrics(pred, truth, times, et, st)
            assert np.isfinite(list(errors.values())).all()
            summary["errors"][entry["arm"]] = errors
            trajectories[entry["arm"].title()] = pred
        for j, ax in enumerate(axes):
            for (name, y), style in zip(trajectories.items(), ["-", "--", ":"]):
                ax.semilogx(times, y[:, j], style, label=name, lw=2)
            ax.axvline(MACRO_START, color=".6", ls="--", lw=1)
            ax.set(
                xlabel="Time (s)", ylabel=["Complex / min(ET, ST)", "Product / ST"][j]
            )
    axes[0].legend(frameon=False)
    fig.savefig(args.out / "field_smoke.png", dpi=150)
    plt.close(fig)
    (args.out / "field_smoke.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        "MM field smoke test passed. Use train.py and evaluate.py for the six-model comparison."
    )


if __name__ == "__main__":
    main()
