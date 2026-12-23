"""Noise model and treatment order for the paired MCF7 Hill refits."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_Accuracy_Benchmarks" / "mcf7"))
from pipeline import HPN, train_pair

SEED = 42


def sample(midas, fit_id):
    """Draw one multivariate 41-readout error vector for each recorded row."""
    df = pd.read_csv(midas)
    inputs = [c for c in df if c.startswith(("TR:", "DA:"))]
    outputs = [c for c in df if c.startswith("DV:")]
    x, y = df[inputs].to_numpy(float), df[outputs].to_numpy(float)
    if x.shape != (312, 13) or y.shape != (312, 41) or not np.isfinite(y).all():
        raise ValueError("Expected the 312 complete rows of MD_MCF7_main.csv")
    design, index = np.unique(x, axis=0, return_inverse=True)
    index = index.reshape(-1)
    if len(design) != 194:
        raise ValueError("Treatment and time groups differ from the MCF7 design")
    centers = np.stack([y[index == i].mean(axis=0) for i in range(len(design))])[index]
    residual = y - centers
    covariance = residual.T @ residual / (len(y) - len(design))
    rng = np.random.default_rng(810000 + fit_id)
    noisy = centers + rng.multivariate_normal(np.zeros(41), covariance, size=len(y),
                                              method="cholesky", check_valid="raise")
    names = [c[3:] for c in outputs]
    vectors = np.unique(x[:, :-1], axis=0)
    labels = []
    for vector in vectors:
        terms = [c.split(":")[1] for c, flag in zip(inputs, vector) if flag]
        stimulus = next((s for s in terms if f"TR:{s}:Stimuli" in inputs), "None")
        inhibitor = next((s for s in terms if f"TR:{s}:Inhibitors" in inputs), "None")
        labels.append(f"{stimulus}_{inhibitor}")
    order = np.argsort(labels)
    return x.astype(np.float32), noisy, names, vectors[order], sorted(labels)


def fit_surrogates(midas, fit_id, quick, out):
    train_pair(*sample(midas, fit_id), SEED, quick, out)
