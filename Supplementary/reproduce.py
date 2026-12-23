"""Check Source Data and reproduce supplementary analyses in separate processes."""

import argparse
import csv
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
URL = "https://github.com/Kiwi-Orange/PAKD/releases/download/source-data-v1/Source_Data.zip"
SHA256 = "da5c4ba57ca5123820bd7ec0e74111f560afca5f74090d463f875228fadc4fca"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path):
    if checksum(path) != SHA256:
        raise ValueError(f"Unexpected archive checksum for {path}. Get the original from {URL}")


def download(path):
    if not path.exists():
        print(f"Downloading {URL}", flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as scratch:
            tmp = Path(scratch) / path.name
            with urllib.request.urlopen(URL, timeout=120) as response, tmp.open("wb") as f:
                shutil.copyfileobj(response, f)
            check(tmp)
            tmp.replace(path)
    return path


def verify_files(data):
    with (data / "File_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("Empty manifest")
    for row in rows:
        path = (data / row["file"]).resolve()
        if not path.is_relative_to(data) or checksum(path) != row["sha256"]:
            raise ValueError(f"Source Data check failed for {path}")
    print(f"Verified {len(rows)} files from the Source Data manifest.", flush=True)


def main():
    scripts = {p.parent.name[:2]: p for p in sorted(HERE.glob("[0-9][0-9]_*/verify.py"))}
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--download", action="store_true", help="Download once and check the published ZIP"
    )
    group.add_argument("--data", type=Path, help="Local Source_Data directory or original ZIP")
    ap.add_argument(
        "--only", nargs="+", choices=sorted(scripts), help="Run selected numbered directories"
    )
    ap.add_argument("--out", type=Path, default=HERE.parent / "_outputs")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    data = download(out / "Source_Data.zip") if args.download else args.data.resolve()
    with tempfile.TemporaryDirectory(dir=out) as temp:
        if data.is_file():
            check(data)
            with ZipFile(data) as z:
                z.extractall(temp)
            data = Path(temp).resolve() / "Source_Data"
        verify_files(data)
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            PYTHONDONTWRITEBYTECODE="1",
            MPLCONFIGDIR=str(out / ".mpl"),
        )
        for key in (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            env[key] = "1"
        selected = args.only or list(scripts)
        for key in selected:
            script = scripts[key]
            dest = out / script.parent.name
            dest.mkdir(exist_ok=True)
            print(f"\n[{script.parent.name}]", flush=True)
            subprocess.run(
                [sys.executable, str(script), "--data", str(data), "--out", str(dest)],
                check=True,
                env=env,
                cwd=dest,
            )
        print(f"\nCompleted {len(selected)} analyses. Results in {out}")


if __name__ == "__main__":
    main()
