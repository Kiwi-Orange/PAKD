#!/usr/bin/env python3
"""Train a structured MM neural flux-field pilot using frozen trajectory increments."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")

import numpy as np
import torch
from torch.nn import functional as F

from mm_vectorfield_core import FluxStudent, export_state

ROOT = Path(__file__).resolve().parent

KD = ROOT.parents[1] / "MMReaction" / "data" / "kd"
INPUT = KD / "teacher_queries.npz"
TRANSITION = KD / "kd_complete_multiple_50_conditions_with_gammas_transition_matrix.npy"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    Path(path).write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def csv_write(path, rows):
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def state_sha(state):
    h = hashlib.sha256()
    for key in ("W1", "b1", "W2", "b2"):
        h.update(key.encode())
        h.update(state[key].tobytes())
    return h.hexdigest()


def build_common(results):
    ids = np.rint(np.linspace(0, 249, 50)).astype(int)
    with np.load(INPUT, allow_pickle=False) as f:
        t = f["times"]
        contexts = f["initial"][ids, :2]
        outputs = f["outputs"].reshape(250, 5000, 4)[ids]
        c_all, p_all = outputs[:, :, 2], outputs[:, :, 3]
        posterior = f["gamma"]
    transition = np.load(TRANSITION, allow_pickle=False)
    assert posterior.shape == (1249999, 2)
    assert np.all(np.diff(t) > 0)
    persistence = -1.0 / np.log(np.clip(np.diag(transition), 1e-6, 0.9999))
    persistence /= persistence.max()
    persistence[np.argmax(persistence)] *= 7.0
    arrays = {
        key: [] for key in ("x0", "x1", "du", "dt", "phase_weights", "validation_mask")
    }
    for i, (et, st) in enumerate(contexts):
        m = min(et, st)
        u = c_all[i] / m
        z = np.column_stack(
            (
                u,
                p_all[i] / st,
                np.full(len(t), (et - 750) / 250),
                np.full(len(t), (st - 750) / 250),
            )
        )
        # The HMM posteriors start at the second sample of the concatenated series.
        ids0 = np.arange(int(i == 0), len(t) - 1)
        j = ids[i] * len(t) + ids0
        g0, g1 = posterior[j - 1], posterior[j]
        np.testing.assert_allclose(g0.sum(1), 1, atol=1e-12)
        weights = 0.5 * ((g0 @ persistence) ** 7 + (g1 @ persistence) ** 7)
        for key, values in zip(
            arrays,
            (
                z[ids0],
                z[ids0 + 1],
                np.diff(u)[ids0],
                np.diff(t)[ids0],
                weights,
                ids0 % 5 == 0,
            ),
        ):
            arrays[key].append(values)
    pairs = {k: np.concatenate(v) for k, v in arrays.items()}
    np.savez_compressed(
        results / "common.npz",
        **pairs,
        contexts=contexts,
        persistence=persistence,
        transition=transition,
    )


def prepare(results, smoke=False):
    results.mkdir(parents=True, exist_ok=True)
    if (results / "protocol.json").exists():
        raise FileExistsError("Choose a new output directory for training.")
    hp = read(ROOT / "training.json")
    if smoke:
        hp.update(updates=5, seeds=[42])
    write(
        results / "protocol.json",
        dict(
            training=hp,
            input_sha256=sha(INPUT),
            transition_sha256=sha(TRANSITION),
            smoke=smoke,
        ),
    )
    build_common(results)
    return hp


def train_one(arguments):
    results, arm, seed = arguments
    results = Path(results)
    torch.set_num_threads(1)
    protocol = read(results / "protocol.json")
    hp = protocol["training"]
    out = results / "models" / f"{arm}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "model_meta.json").exists():
        meta = read(out / "model_meta.json")
        if meta["protocol_sha256"] != sha(results / "protocol.json") or meta[
            "model_sha256"
        ] != sha(out / "model.npz"):
            raise ValueError("Existing model changed")
        return meta
    with np.load(results / "common.npz") as a:
        x0 = torch.tensor(a["x0"])
        x1 = torch.tensor(a["x1"])
        du = torch.tensor(a["du"])
        dt = torch.tensor(a["dt"])
        w = torch.tensor(
            a["phase_weights"] if arm == "phase" else np.ones(len(a["du"]))
        )
        mask = a["validation_mask"].copy()
    train = np.flatnonzero(~mask)
    validation = torch.tensor(np.flatnonzero(mask))
    torch.manual_seed(seed)
    model = FluxStudent()
    initial_hash = state_sha(export_state(model))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"]
    )
    rng = np.random.default_rng(seed + 10000)
    batch_hash = hashlib.sha256()
    best = None
    best_value = float("inf")
    best_step = None
    history = []
    started = time.perf_counter()

    def loss(indices):
        predicted = (
            0.5 * dt[indices] * (model(x0[indices])[:, 0] + model(x1[indices])[:, 0])
        )
        residual = (predicted - du[indices]) / torch.maximum(
            torch.abs(du[indices]), torch.tensor(0.001)
        )
        per = F.smooth_l1_loss(
            residual, torch.zeros_like(residual), reduction="none", beta=1.0
        )
        return (per * w[indices]).sum() / w[indices].sum()

    for step in range(1, hp["updates"] + 1):
        indices = train[rng.integers(len(train), size=hp["batch_size"])]
        batch_hash.update(indices.astype("<i8").tobytes())
        idx = torch.from_numpy(indices)
        lr = hp["final_learning_rate"] + 0.5 * (
            hp["learning_rate"] - hp["final_learning_rate"]
        ) * (1 + np.cos(np.pi * (step - 1) / (hp["updates"] - 1)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad()
        value = loss(idx)
        if not torch.isfinite(value):
            raise ValueError("Nonfinite training loss")
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), hp["gradient_clip"])
        optimizer.step()
        if step % 100 == 0 or step == hp["updates"]:
            with torch.no_grad():
                pieces = []
                for chunk in validation.split(8192):
                    # Exact weighted global validation average, no equal-chunk weighting.
                    pieces.append((float(loss(chunk)), float(w[chunk].sum())))
                val = sum(a * b for a, b in pieces) / sum(b for _, b in pieces)
            history.append(
                {
                    "step": step,
                    "training_batch_loss": float(value.detach()),
                    "validation_loss": val,
                    "learning_rate": float(lr),
                }
            )
            if val < best_value:
                best_value = val
                best = export_state(model)
                best_step = step
    np.savez_compressed(out / "model.npz", **best)
    csv_write(out / "history.csv", history)
    meta = {
        "arm": arm,
        "seed": seed,
        "checkpoint": str((out / "model.npz").relative_to(results)),
        "model_sha256": sha(out / "model.npz"),
        "protocol_sha256": sha(results / "protocol.json"),
        "common_sha256": sha(results / "common.npz"),
        "updates_completed": hp["updates"],
        "best_validation_step": best_step,
        "best_validation_loss": best_value,
        "initial_state_sha256": initial_hash,
        "all_batch_indices_sha256": batch_hash.hexdigest(),
        "training_seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    write(out / "model_meta.json", meta)
    print(
        json.dumps(
            {
                "completed": arm,
                "seed": seed,
                "validation_loss": best_value,
                "seconds": meta["training_seconds"],
            }
        ),
        flush=True,
    )
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hp = prepare(args.out)
    jobs = [(str(args.out), arm, seed) for arm in hp["arms"] for seed in hp["seeds"]]
    models = list(map(train_one, jobs))
    write(args.out / "training_summary.json", {"models": models})


if __name__ == "__main__":
    main()
