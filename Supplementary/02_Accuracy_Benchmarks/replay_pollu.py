"""Reproduce the trajectories for S2 with the original POLLU code. Keep the original files unchanged."""

from pathlib import Path
import sys, os, json, warnings

for n in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
]:
    os.environ[n] = "1"
sys.dont_write_bytecode = True
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path("_outputs/pollu_replay"))
dest = parser.parse_args().out.resolve()
project = Path(__file__).resolve().parents[2]
os.chdir(project / "POLLU")
dest.mkdir(parents=True, exist_ok=True)
os.environ.update(
    MPLBACKEND="Agg", MPLCONFIGDIR=str(dest / "mpl"), XDG_CACHE_HOME=str(dest / "mpl")
)
sys.path.insert(0, str(project / "POLLU"))
import numpy as np, scipy, torch, matplotlib

torch.set_num_threads(1)
import make_nature_figure as main
import test_student as ts

teacher = main.load_checkpoint_model(main.TEACHER_MODEL, False)
student = main.load_checkpoint_model(main.STUDENT_MODEL, True)
cond = main.generate_stiffness_conditions(n_extra=11)
# Count fallback calls for diagnostics without modifying any solver result.
multi = main.solve_qssa_multi_species
single = ts.solve_qssa_single_species
flags = []


def watched(*args, **kwargs):
    flags.append(False)
    return multi(*args, **kwargs)


def counted(*args, **kwargs):
    flags[-1] = True
    return single(*args, **kwargs)


main.solve_qssa_multi_species = watched
ts.solve_qssa_single_species = counted
with warnings.catch_warnings(record=True) as raised:
    warnings.simplefilter("once", category=RuntimeWarning)
    values = main.compute_all_trajectories(teacher, student, cond)
out = dict(
    numpy=np.__version__,
    scipy=scipy.__version__,
    torch=torch.__version__,
    matplotlib=matplotlib.__version__,
    warnings=sorted(set(str(m.message) for m in raised)),
)
assert len(flags) == 12000
mask = np.array(flags, dtype=bool).reshape(12, 1000)
out["fallback_calls_by_condition"] = mask.sum(axis=1).tolist()
qerr = np.abs(values["qssa"] - values["analytical"])
for i in [4, 5, 9]:
    c, t = np.unravel_index(np.argmax(qerr[:, :, i]), qerr[:, :, i].shape)
    out["y" + str(i + 1)] = {
        "peak_condition": int(c + 1),
        "time_s": float(main.TIME_POINTS[t]),
        "max_error": float(qerr[c, t, i]),
        "fallback_for_max": bool(mask[c, t]),
        "fallback_share_of_sse": float(
            np.sum(qerr[:, :, i][mask] ** 2) / np.sum(qerr[:, :, i] ** 2)
        ),
    }
print(json.dumps(out, indent=2))
(dest / "replay.json").write_text(json.dumps(out, indent=2) + "\n")
np.savez(dest / "replay.npz", **values, conditions=cond, used_sequential_fallback=mask)
