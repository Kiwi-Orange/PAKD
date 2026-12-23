#!/usr/bin/env python3
"""Independent MM vector-field integration, work and local-spectrum pilot.

The neural RHS is reconstructed in float64 NumPy from four checkpoint tensors.
This deliberately does not import the training RHS.  No old experiment is read
or modified.  All error thresholds, windows and budgets are declared below.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.integrate import BDF, RK45, Radau
from scipy.special import expit
import torch


CONDITIONS = np.array([[600.0, 900.0], [800.0, 800.0], [950.0, 600.0]])
T0, T1, T_EXTERNAL = 1e-8, 1.0, 100.0
MACRO_START = 1e-3
RTOLS = (1e-3, 1e-5, 1e-7)
ACCURACY_GATES = (0.01, 0.02)
SOLVERS = {"RK45": RK45, "Radau": Radau, "BDF": BDF}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_json(path, obj):
    path.write_text(json.dumps(clean(obj), indent=2, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"Refuse empty CSV: {path}")
    fields = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def grid_midpoints(start, stop, count=1001):
    edges = np.geomspace(start, stop, count + 1)
    return np.sqrt(edges[:-1] * edges[1:])


def physical_rhs(z, et, st):
    u, v = z
    m = min(et, st)
    c = m * u
    return np.array([(100 * (et - c) * (st - c - st * v) - 11 * c) / m,
                     c / st])


def physical_jac(z, et, st):
    u, v = z
    m = min(et, st)
    c = m * u
    return np.array([[-100 * (et + st - 2 * c - st * v) - 11,
                      -100 * (et - c) * st / m], [m / st, 0.0]])


class IndependentRateNet:
    """Float64 reconstruction of raw4 -> 128 tanh -> raw2 rate network."""

    def __init__(self, checkpoint):
        with np.load(checkpoint, allow_pickle=False) as bundle:
            if set(bundle.files) != {"W1", "b1", "W2", "b2"}:
                raise ValueError(f"Unexpected NPZ model fields: {bundle.files}")
            tensors = {key: np.asarray(bundle[key], dtype=np.float64) for key in bundle.files}
        selected = []
        self.tensor_names = {}
        for shape in ((128, 4), (128,), (2, 128), (2,)):
            matches = [(name, a) for name, a in tensors.items() if a.shape == shape]
            if len(matches) != 1:
                raise ValueError(f"Need exactly one tensor {shape}; got {[x[0] for x in matches]}")
            name, array = matches[0]
            selected.append(np.array(array, copy=True))
            self.tensor_names[str(shape)] = name
        self.w0, self.b0, self.w1, self.b1 = selected
        self.parameter_count = sum(a.size for a in selected)
        self.checkpoint_sha256 = sha(Path(checkpoint))

    def raw(self, z, et, st):
        x = np.array([z[0], z[1], (et - 750) / 250, (st - 750) / 250])
        h = np.tanh(self.w0 @ x + self.b0)
        output = self.w1 @ h + self.b1
        do_dz = (self.w1 * (1 - h * h)[None, :]) @ self.w0[:, :2]
        return output, do_dz

    def rhs(self, z, et, st):
        output, _ = self.raw(z, et, st)
        a, b = 100 * np.logaddexp(0, output[0]), 1 + 10 * np.logaddexp(0, output[1])
        m = min(et, st)
        c = m * z[0]
        return np.array([(a * (et - c) * (st - c - st * z[1]) - b * c) / m,
                         c / st])

    def jac(self, z, et, st):
        u, v = z
        m = min(et, st)
        q, r = et - m * u, st - m * u - st * v
        output, do_dz = self.raw(z, et, st)
        a, b = 100 * np.logaddexp(0, output[0]), 1 + 10 * np.logaddexp(0, output[1])
        da = 100 * expit(output[0]) * do_dz[0]
        db = 10 * expit(output[1]) * do_dz[1]
        return np.array([[da[0] * q * r / m - a * (q + r) - db[0] * u - b,
                          da[1] * q * r / m - a * q * st / m - db[1] * u],
                         [m / st, 0.0]])

    def torch_rhs(self, z, et, st):
        x = torch.stack([z[0], z[1], z.new_tensor((et - 750) / 250),
                         z.new_tensor((st - 750) / 250)])
        h = torch.tanh(torch.from_numpy(self.w0) @ x + torch.from_numpy(self.b0))
        output = torch.from_numpy(self.w1) @ h + torch.from_numpy(self.b1)
        a = 100 * torch.nn.functional.softplus(output[0])
        b = 1 + 10 * torch.nn.functional.softplus(output[1])
        m = min(et, st)
        c = m * z[0]
        return torch.stack([(a * (et - c) * (st - c - st * z[1]) - b * c) / m,
                            c / st])


class BudgetExceeded(Exception):
    pass


def integrate(rhs, jac, method, times, et, st, rtol, *, t_bound=T1,
              max_rhs=200000, max_seconds=30.0, max_steps=100000, atol=None):
    """Record accepted internal steps; dense sampling does not count as work."""
    started = time.perf_counter()
    calls = 0
    solver = None
    accepted_times = [T0]
    accepted_states = [np.zeros(2)]
    predictions = np.full((len(times), 2), np.nan)
    next_index = 0
    status, message = "not_started", ""

    def checked_rhs(t, z):
        nonlocal calls
        if calls >= max_rhs:
            raise BudgetExceeded("rhs_call_budget")
        if calls % 32 == 0 and time.perf_counter() - started > max_seconds:
            raise BudgetExceeded("wall_clock_budget")
        calls += 1
        result = rhs(z, et, st)
        if not np.isfinite(result).all():
            raise FloatingPointError("nonfinite_rhs")
        return result

    try:
        kwargs = {"rtol": rtol, "atol": rtol * 1e-3 if atol is None else atol}
        if method in ("Radau", "BDF"):
            kwargs["jac"] = lambda t, z: jac(z, et, st)
        solver = SOLVERS[method](checked_rhs, T0, np.zeros(2), t_bound, **kwargs)
        while solver.status == "running":
            if len(accepted_times) - 1 >= max_steps:
                raise BudgetExceeded("accepted_step_budget")
            previous = solver.t
            step_message = solver.step()
            if solver.t > previous:
                accepted_times.append(solver.t)
                accepted_states.append(solver.y.copy())
                interpolator = solver.dense_output()
                end_index = int(np.searchsorted(times, solver.t, side="right"))
                if end_index > next_index:
                    predictions[next_index:end_index] = interpolator(times[next_index:end_index]).T
                    next_index = end_index
            if solver.status == "failed":
                message = str(step_message)
        status = "success" if solver.status == "finished" else "solver_failed"
    except BudgetExceeded as error:
        status, message = "budget_exceeded", str(error)
    except (FloatingPointError, ValueError, OverflowError, RuntimeError) as error:
        status, message = "exception", f"{type(error).__name__}: {error}"
    if status == "success" and (next_index != len(times) or not np.isfinite(predictions).all()):
        status, message = "incomplete_output", "Evaluation grid not covered by completed solve"
    dt = np.diff(accepted_times)
    record = {"status": status, "message": message, "method": method, "rtol": rtol,
              "atol": rtol * 1e-3 if atol is None else atol, "t_start": T0, "t_bound": t_bound,
              "last_accepted_time": accepted_times[-1], "rhs_calls_total": calls,
              "nfev": int(solver.nfev) if solver is not None else 0,
              "njev": int(solver.njev) if solver is not None else 0,
              "nlu": int(solver.nlu) if solver is not None else 0,
              "accepted_steps": len(dt), "wall_seconds": time.perf_counter() - started,
              "step_min": float(np.min(dt)) if len(dt) else np.nan,
              "step_median": float(np.median(dt)) if len(dt) else np.nan,
              "step_p90": float(np.quantile(dt, .9)) if len(dt) else np.nan,
              "step_max": float(np.max(dt)) if len(dt) else np.nan}
    return record, predictions, np.array(accepted_times), np.array(accepted_states)


def normalized_species(z, et, st):
    m = min(et, st)
    u, v = np.asarray(z).T
    return np.column_stack([1 - m * u / et, 1 - m * u / st - v, u, v])


def error_metrics(z, truth, times, et, st, own_truth=None):
    errors = normalized_species(z, et, st) - normalized_species(truth, et, st)
    output = {}
    for window, mask in (("full", np.ones(len(times), dtype=bool)),
                         ("macro", times >= MACRO_START)):
        value = errors[mask]
        output[f"{window}_nrmse"] = float(np.sqrt(np.mean(value ** 2))) if np.isfinite(value).all() else np.nan
        output[f"{window}_max_abs_normalized_error"] = float(np.max(np.abs(value))) if np.isfinite(value).all() else np.nan
        if own_truth is not None:
            own_error = normalized_species(z, et, st) - normalized_species(own_truth, et, st)
            value = own_error[mask]
            output[f"{window}_integration_nrmse"] = float(np.sqrt(np.mean(value ** 2))) if np.isfinite(value).all() else np.nan
    species = normalized_species(z, et, st)
    output["minimum_normalized_species"] = float(np.nanmin(species)) if np.isfinite(species).any() else np.nan
    return output


def spectrum(jac, states, et, st):
    matrices = np.array([jac(z, et, st) for z in states])
    if not np.isfinite(matrices).all():
        raise FloatingPointError("Nonfinite spectrum Jacobian")
    eigen = np.linalg.eigvals(matrices)
    threshold = np.maximum(1e-10, 1e-10 * np.max(np.abs(eigen), axis=1))
    stable = eigen.real < -threshold[:, None]
    positive = np.any(eigen.real > threshold[:, None], axis=1)
    neutral = np.any(np.abs(eigen.real) <= threshold[:, None], axis=1)
    valid = stable.all(axis=1)
    ratio = np.full(len(states), np.nan)
    rate = -eigen.real
    ratio[valid] = rate[valid].max(axis=1) / rate[valid].min(axis=1)
    maximum_decay = np.max(np.where(stable, rate, 0.0), axis=1)
    maximum_decay[~stable.any(axis=1)] = np.nan
    summaries = {"two_stable_fraction": float(valid.mean()), "positive_fraction": float(positive.mean()),
                 "neutral_fraction": float(neutral.mean()),
                 "complex_fraction": float(np.any(np.abs(eigen.imag) > threshold[:, None], axis=1).mean()),
                 "ratio_median": float(np.nanmedian(ratio)) if valid.any() else np.nan,
                 "ratio_max": float(np.nanmax(ratio)) if valid.any() else np.nan,
                 "maximum_decay_median": float(np.nanmedian(maximum_decay)),
                 "maximum_decay_max": float(np.nanmax(maximum_decay))}
    return summaries, eigen, ratio, maximum_decay


def load_models(result, manifest_path):
    manifest = json.loads(manifest_path.read_text())
    entries = manifest.get("models", manifest.get("completed_models", []))
    models = [{"model_id": "physical", "arm": "physical", "seed": -1,
               "rhs": physical_rhs, "jac": physical_jac, "checkpoint": None}]
    for entry in entries:
        checkpoint = Path(entry.get("checkpoint", entry.get("path", "")))
        if not checkpoint.is_absolute():
            checkpoint = result / checkpoint
        net = IndependentRateNet(checkpoint)
        arm, seed = entry["arm"], int(entry["seed"])
        models.append({"model_id": f"{arm}_seed_{seed}", "arm": arm, "seed": seed,
                       "rhs": net.rhs, "jac": net.jac, "net": net,
                       "checkpoint": str(checkpoint.relative_to(result)), "checkpoint_sha256": net.checkpoint_sha256})
    if len(models) != 7 or len({model["model_id"] for model in models}) != 7:
        raise ValueError("Require exactly six distinct trained models plus physical baseline")
    if {(model["arm"], model["seed"]) for model in models[1:]} != {
            (arm, seed) for arm in ("uniform", "phase") for seed in (42, 142, 242)}:
        raise ValueError("Training arms or seed grid changed")
    return models


def make_protocol(args):
    return {"study": "MM explicit vector field",
            "source_sha256": sha(Path(__file__)), "conditions_ET_ST": CONDITIONS,
            "coordinates": "u=ES/min(ET,ST), v=P/ST; fixed ET,ST are parameters",
            "physical_parameters": {"k1": 100, "km1": 10, "k2": 1},
            "initial_time": T0, "initial_state_u_v": [0, 0], "main_end": T1,
            "external_end": T_EXTERNAL, "macro_start": MACRO_START,
            "evaluation_grid": "1001 geometric cell midpoints, not solver output steps",
            "spectrum_grid": "501 geometric times including both main endpoints",
            "methods": ["RK45", "Radau"], "rtols": RTOLS,
            "normalized_atol": "rtol*1e-3", "reference_rtol": 2e-11,
            "reference_atol": 1e-12,
            "reference_methods": ["Radau", "BDF"],
            "max_rhs_calls_per_solve": args.max_rhs, "max_seconds_per_solve": args.max_seconds,
            "max_accepted_steps_per_solve": 100000,
            "accuracy_gates": ACCURACY_GATES,
            "nrmse": "sqrt(mean over times and four species of squared normalized errors)",
            "species_scales_E_S_ES_P": "[ET,ST,min(ET,ST),ST]; identical across models",
            "work": "accepted internal steps and RHS calls; walltime is implementation dependent",
            "matched_rule": "minimum measured work among successful tolerance-grid rows meeting same error budget; no exact equal-achieved-error claim",
            "spectrum_rule": "ratio only if both Re(lambda)<-max(1e-10,1e-10*max|lambda|); otherwise NaN",
            "scope": "new explicit learned-rate vectorfield pilot; not the original PAKD time-to-state Student",
            "positivity": "no state or prediction clipping; structural rates are positive"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--max-rhs", type=int, default=200000)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--overwrite-evaluation", action="store_true")
    args = parser.parse_args()
    result = args.result_dir.resolve()
    result.mkdir(parents=True, exist_ok=True)
    protocol_path = result / "evaluation_protocol.json"
    protocol = clean(make_protocol(args))
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise ValueError("Evaluation protocol changed after preparation; use a new study directory")
    if not protocol_path.exists():
        write_json(protocol_path, protocol)
    if args.prepare_only:
        print(json.dumps({"prepared": str(protocol_path), "sha256": sha(protocol_path)}), flush=True)
        return
    if (result / "evaluation_summary.json").exists() and not args.overwrite_evaluation:
        raise ValueError("Completed evaluation exists; use --overwrite-evaluation only for authorized reproducibility")
    manifest_path = args.model_manifest or result / "training_summary.json"
    models = load_models(result, manifest_path)
    with np.load(result / "common.npz", allow_pickle=False) as common:
        contexts = common["contexts"]
    for condition in CONDITIONS:
        if np.any(np.all(np.isclose(contexts, condition, rtol=0, atol=1e-10), axis=1)):
            raise AssertionError("An evaluation context is also a selected training context")
    times = grid_midpoints(T0, T1)
    external_times = grid_midpoints(T0, T_EXTERNAL)
    spectrum_times = np.geomspace(T0, T1, 501)
    # All required grids are requested directly from accepted-step interpolants.
    reference_times = np.unique(np.r_[times, spectrum_times])
    truth = np.empty((3, len(times), 2))
    truth_spectrum = np.empty((3, len(spectrum_times), 2))
    truth_external = np.empty((3, len(external_times), 2))
    reference_rows, reference_checks = [], []
    for condition_index, (et, st) in enumerate(CONDITIONS):
        main_references, external_references = [], []
        for method in ("Radau", "BDF"):
            record, prediction, _, _ = integrate(physical_rhs, physical_jac, method, reference_times,
                                                 et, st, 2e-11, max_rhs=args.max_rhs,
                                                 max_seconds=args.max_seconds, atol=1e-12)
            record.update(condition_index=condition_index, role="physical_main_reference")
            reference_rows.append(record)
            if record["status"] != "success":
                raise RuntimeError(f"Physical main reference failed: {record}")
            main_references.append(prediction)
            ext_record, ext_prediction, _, _ = integrate(physical_rhs, physical_jac, method, external_times,
                                                         et, st, 2e-11, t_bound=T_EXTERNAL,
                                                         max_rhs=args.max_rhs, max_seconds=args.max_seconds, atol=1e-12)
            ext_record.update(condition_index=condition_index, role="physical_external_reference")
            reference_rows.append(ext_record)
            if ext_record["status"] != "success":
                raise RuntimeError(f"Physical external reference failed: {ext_record}")
            external_references.append(ext_prediction)
        truth[condition_index] = main_references[0][np.searchsorted(reference_times, times)]
        truth_spectrum[condition_index] = main_references[0][np.searchsorted(reference_times, spectrum_times)]
        truth_external[condition_index] = external_references[0]
        for label, pair, grid in (("main", main_references, reference_times),
                                  ("external", external_references, external_times)):
            metrics = error_metrics(pair[0], pair[1], grid, et, st)
            reference_checks.append({"condition_index": condition_index, "window": label, **metrics})
            if metrics["full_max_abs_normalized_error"] > 1e-6:
                raise AssertionError(f"Reference crosscheck disagreement: {reference_checks[-1]}")
    write_json(result / "reference_checks.json", {"checks": reference_checks, "solves": reference_rows})
    print("Independent physical main/external references crosschecked", flush=True)

    own_reference = np.full((7, 3, len(times), 2), np.nan)
    own_spectrum = np.full((7, 3, len(spectrum_times), 2), np.nan)
    own_reference[0], own_spectrum[0] = truth, truth_spectrum
    own_rows, external_rows, jac_checks = [], [], []
    for model_index, model in enumerate(models):
        for condition_index, (et, st) in enumerate(CONDITIONS):
            if model_index == 0:
                continue
            pair = []
            for method in ("Radau", "BDF"):
                record, prediction, _, _ = integrate(model["rhs"], model["jac"], method, reference_times,
                                                     et, st, 2e-11, max_rhs=args.max_rhs,
                                                     max_seconds=args.max_seconds, atol=1e-12)
                record.update(model_id=model["model_id"], condition_index=condition_index)
                own_rows.append(record)
                pair.append(prediction if record["status"] == "success" else None)
            if all(p is not None for p in pair):
                check = error_metrics(pair[0], pair[1], reference_times, et, st)
                if check["full_max_abs_normalized_error"] > 1e-5:
                    raise AssertionError(f"Student tight Radau/BDF disagree: {model['model_id']}, {check}")
                own_rows[-1].update(crosscheck_full_max_abs_normalized_error=check["full_max_abs_normalized_error"])
                own_reference[model_index, condition_index] = pair[0][np.searchsorted(reference_times, times)]
                own_spectrum[model_index, condition_index] = pair[0][np.searchsorted(reference_times, spectrum_times)]
            for state in truth_spectrum[condition_index, np.linspace(0, 500, 9, dtype=int)]:
                net = model["net"]
                autograd = torch.autograd.functional.jacobian(
                    lambda z: net.torch_rhs(z, et, st), torch.tensor(state, dtype=torch.float64)).numpy()
                analytical = model["jac"](state, et, st)
                step = 1e-5
                fd = np.column_stack([(model["rhs"](state + np.eye(2)[j] * step, et, st)
                                       - model["rhs"](state - np.eye(2)[j] * step, et, st)) / (2 * step)
                                      for j in range(2)])
                scale = max(1.0, np.max(np.abs(analytical)))
                check = {"model_id": model["model_id"], "condition_index": condition_index,
                         "state": state, "autograd_scaled_max_difference": float(np.max(np.abs(autograd - analytical)) / scale),
                         "central_difference_scaled_max_difference": float(np.max(np.abs(fd - analytical)) / scale)}
                independent_torch_value = net.torch_rhs(torch.tensor(state, dtype=torch.float64), et, st).detach().numpy()
                value_scale = max(1.0, np.max(np.abs(independent_torch_value)))
                check["rhs_torch_scaled_max_difference"] = float(np.max(np.abs(
                    independent_torch_value - model["rhs"](state, et, st))) / value_scale)
                if (check["autograd_scaled_max_difference"] > 1e-10
                        or check["central_difference_scaled_max_difference"] > 1e-5
                        or check["rhs_torch_scaled_max_difference"] > 1e-10):
                    raise AssertionError(f"Independent learned RHS Jacobian failed: {check}")
                jac_checks.append(check)
            record, prediction, _, _ = integrate(model["rhs"], model["jac"], "Radau", external_times,
                                                 et, st, 2e-11, t_bound=T_EXTERNAL,
                                                 max_rhs=args.max_rhs, max_seconds=args.max_seconds, atol=1e-12)
            record.update(model_id=model["model_id"], arm=model["arm"], seed=model["seed"], condition_index=condition_index,
                          **error_metrics(prediction, truth_external[condition_index], external_times, et, st))
            external_rows.append(record)
        print(f"Tight/self/external validation: {model['model_id']}", flush=True)
    write_json(result / "jacobian_validation.json", {"passed": True, "checks": jac_checks})
    write_json(result / "tight_self_reference_solves.json", own_rows)
    write_csv(result / "external_validation.csv", external_rows)

    spectrum_rows, eigens, ratios, decay_rates = [], [], [], []
    for model_index, model in enumerate(models):
        for condition_index, (et, st) in enumerate(CONDITIONS):
            for state_source, states in (("physical_reference", truth_spectrum[condition_index]),
                                         ("own_rollout", own_spectrum[model_index, condition_index])):
                if not np.isfinite(states).all():
                    continue
                summary, eigen, ratio, maximum_decay = spectrum(model["jac"], states, et, st)
                spectrum_rows.append({"model_id": model["model_id"], "arm": model["arm"], "seed": model["seed"],
                                      "condition_index": condition_index, "state_source": state_source, **summary})
                eigens.append(eigen); ratios.append(ratio); decay_rates.append(maximum_decay)
    write_csv(result / "spectrum_metrics.csv", spectrum_rows)
    write_json(result / "spectrum_row_index.json", [{k: row[k] for k in ("model_id", "condition_index", "state_source")} for row in spectrum_rows])

    rows, run_predictions, steps = [], [], {}
    for model_index, model in enumerate(models):
        for condition_index, (et, st) in enumerate(CONDITIONS):
            for method in ("RK45", "Radau"):
                for rtol in RTOLS:
                    run_id = len(rows)
                    record, prediction, internal_t, internal_z = integrate(
                        model["rhs"], model["jac"], method, times, et, st, rtol,
                        max_rhs=args.max_rhs, max_seconds=args.max_seconds)
                    record = {"run_id": run_id, "model_id": model["model_id"], "arm": model["arm"],
                              "seed": model["seed"], "condition_index": condition_index, "ET": et, "ST": st,
                              **record, **error_metrics(prediction, truth[condition_index], times, et, st,
                                                       own_reference[model_index, condition_index])}
                    rows.append(record)
                    run_predictions.append(prediction)
                    steps[f"run_{run_id:03d}_times"] = internal_t
                    steps[f"run_{run_id:03d}_states"] = internal_z
            print(f"Main solves {len(rows)}/126: {model['model_id']} condition {condition_index}", flush=True)
            write_csv(result / "solver_metrics.csv", rows)
    if len(rows) != 126:
        raise AssertionError("Incomplete declared main tolerance grid")
    matched_rows = []
    for model in models:
        for condition_index in range(3):
            for method in ("RK45", "Radau"):
                for window in ("full", "macro"):
                    for gate in ACCURACY_GATES:
                        candidates = [r for r in rows if r["model_id"] == model["model_id"]
                                      and r["condition_index"] == condition_index and r["method"] == method
                                      and r["status"] == "success" and r[f"{window}_nrmse"] <= gate]
                        chosen = min(candidates, key=lambda r: (r["rhs_calls_total"], r["accepted_steps"])) if candidates else None
                        matched_rows.append({"model_id": model["model_id"], "arm": model["arm"], "seed": model["seed"],
                                             "condition_index": condition_index, "method": method, "window": window,
                                             "error_budget": gate, "gate_met": bool(chosen),
                                             "run_id": chosen["run_id"] if chosen else -1,
                                             "achieved_nrmse": chosen[f"{window}_nrmse"] if chosen else np.nan,
                                             "rhs_calls_total": chosen["rhs_calls_total"] if chosen else np.nan,
                                             "nfev": chosen["nfev"] if chosen else np.nan,
                                             "accepted_steps": chosen["accepted_steps"] if chosen else np.nan,
                                             "rtol": chosen["rtol"] if chosen else np.nan})
    write_csv(result / "matched_accuracy.csv", matched_rows)
    np.savez_compressed(result / "integration_steps.npz", **steps)
    np.savez_compressed(result / "evaluation_arrays.npz", times=times, external_times=external_times,
                        spectrum_times=spectrum_times, conditions=CONDITIONS,
                        model_ids=np.array([m["model_id"] for m in models]),
                        physical_truth=truth, physical_truth_spectrum=truth_spectrum,
                        physical_truth_external=truth_external, own_reference=own_reference,
                        own_spectrum=own_spectrum, run_predictions=np.array(run_predictions),
                        spectrum_eigenvalues=np.array(eigens), spectrum_ratios=np.array(ratios),
                        spectrum_maximum_decay=np.array(decay_rates))
    summary = {"complete": True, "main_runs": len(rows),
               "successful_main_runs": sum(row["status"] == "success" for row in rows),
               "budget_exceeded_main_runs": sum(row["status"] == "budget_exceeded" for row in rows),
               "other_failed_main_runs": sum(row["status"] not in ("success", "budget_exceeded") for row in rows),
               "model_manifest_sha256": sha(manifest_path), "evaluation_protocol_sha256": sha(protocol_path),
               "models": [{k: v for k, v in model.items() if k not in ("rhs", "jac", "net")} for model in models],
               "jacobian_crosschecks": len(jac_checks), "spectrum_rows": len(spectrum_rows),
               "matched_error_budget_rows": len(matched_rows),
               "limitations": ["New structured neural reaction-rate vector field, not original PAKD Student",
                               "RHS work and local spectra are different measurements",
                               "Tolerance grid matches error budgets, not identical achieved error",
                               "Budget truncation is retained as a separate outcome",
                               "Physical stoichiometry and Pdot=ES are explicit architecture priors"]}
    summary["output_sha256"] = {name: sha(result / name) for name in (
        "solver_metrics.csv", "matched_accuracy.csv", "spectrum_metrics.csv", "external_validation.csv",
        "reference_checks.json", "jacobian_validation.json", "tight_self_reference_solves.json",
        "spectrum_row_index.json", "integration_steps.npz", "evaluation_arrays.npz")}
    write_json(result / "evaluation_summary.json", summary)
    print(json.dumps(clean(summary), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
