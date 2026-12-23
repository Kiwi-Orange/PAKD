"""Restore the two original MM query matrices and teacher observations losslessly."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
STEM = "kd_complete_multiple_50_conditions"


def queries():
    with np.load(ROOT / "data/kd/teacher_queries.npz") as archive:
        time = archive["times"]
        initial = archive["initial"]
        x = np.column_stack([np.tile(time, len(initial)), np.repeat(initial, len(time), axis=0)])
        raw = np.column_stack([x, archive["outputs"]])
        # The first row of the concatenated sequence has no preceding time increment.
        annotated = np.column_stack([raw[1:], archive["gamma"]])
        annotated[:, 0] = np.tile(archive["log_times"], len(initial))[1:]
        return raw, annotated


def main():
    raw, annotated = queries()
    folder = ROOT / "data"
    with np.load(folder / "teacher/observations.npz") as f:
        observed = f["observed"]
    for path, data in [
        (folder / "kd" / (STEM + ".npy"), raw),
        (folder / "kd" / (STEM + "_with_gammas.npy"), annotated),
        (folder / "teacher/teacher_combined_multiple_50_conditions.npy", observed),
    ]:
        if path.exists():
            if not np.array_equal(np.load(path, mmap_mode="r"), data):
                raise FileExistsError(f"Different data already exist in {path}")
        else:
            np.save(path, data)
        print(path.name, data.shape)


if __name__ == "__main__":
    main()
