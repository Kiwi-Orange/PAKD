"""Render the four benchmark figures and trajectory supplements with the archived models."""

from pathlib import Path
import argparse, os, subprocess, sys

ROOT = Path(__file__).resolve().parent
TARGETS = {
    "2": "MMReaction/make_nature_figure.py",
    "3": "POLLU/make_nature_figure.py",
    "4": "Fisher–KPP/make_nature_figure.py",
    "5": "HPN-DREAM/make_nature_figure.py",
    "6": "HPN-DREAM/make_candidate_networks.py",
    "S1": "Supplementary/01_Hidden_Distillation/plot_s1.py",
    "S2-S3": "POLLU/make_supplementary_figures.py",
    "S4": "Fisher–KPP/make_supplementary_3d_figure.py",
    "S5": "Fisher–KPP/make_supplementary_figures.py",
    "S6-S7": "HPN-DREAM/make_supplementary_figures.py",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--only", nargs="+", choices=list(TARGETS), default=list(TARGETS))
    p.add_argument(
        "--data",
        type=Path,
        default=ROOT / "Source_Data",
        help="Unpacked Source_Data directory for Fig. 6 and Fig. S1",
    )
    args = p.parse_args()
    extra = {"6", "S1"}
    if extra.intersection(args.only) and not (args.data / "File_manifest.csv").is_file():
        p.error("For 6 or S1 provide --data pointing to the unpacked Source_Data folder.")
    env = dict(os.environ, MPLBACKEND="Agg", PYTHONDONTWRITEBYTECODE="1")
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[var] = "1"
    for target in args.only:
        print(f"Rendering {target}", flush=True)
        cmd = [sys.executable, str(ROOT / TARGETS[target])]
        if target in extra:
            cmd += [
                "--data",
                str(args.data.resolve()),
                "--out",
                str(ROOT / "_outputs" / f"Fig_{target}"),
            ]
        subprocess.run(cmd, cwd=ROOT, check=True, env=env)


if __name__ == "__main__":
    main()
