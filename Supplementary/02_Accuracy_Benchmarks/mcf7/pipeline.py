"""Shared MCF7 Teacher, HMM and Student training routines."""
import copy
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

HPN = Path(__file__).resolve().parents[3] / "HPN-DREAM"
sys.path.insert(0, str(HPN))
from models import ResidualMLP
from HMM_clustering import MCF7SignalingHMMClustering
from PAKD import PAKDLoss

def predict(model, x, hidden=False):
    model.eval()
    fn = model.get_hidden_representation if hidden else model
    with torch.no_grad():
        return np.concatenate([fn(t).numpy() for t in torch.from_numpy(x).split(2048)])


def fit_teacher(x, y, epochs, seed):
    torch.manual_seed(seed)
    model = ResidualMLP(input_size=13, output_size=41, hidden_dim=128, num_blocks=3)
    dataset = TensorDataset(torch.from_numpy(x), torch.tensor(y, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=32, shuffle=True,
                        generator=torch.Generator().manual_seed(seed + 1000))
    opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=50)
    best, wait = float("inf"), 0
    history = []
    for epoch in range(epochs):
        model.train()
        total = 0.
        for bx, by in loader:
            opt.zero_grad()
            loss = (model(bx) - by).square().mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Teacher loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
            total += float(loss.detach()) * len(bx)
        error = total / len(x)
        history.append(error)
        if error < best:
            best, state, wait = error, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
        schedule.step(error)
        if wait >= 300:
            break
    model.load_state_dict(state)
    return model, history


def phase_weights(x, y, names, vectors, labels, times, seed):
    nc, nt = len(vectors), len(times)
    ci, ti = np.repeat(np.arange(nc), nt), np.tile(np.arange(nt), nc)
    data = dict(predictions=y, X_high_res=x, time_points=times, condition_indices=ci,
                time_indices=ti, treatment_conditions=vectors, n_conditions=nc, n_time_points=nt,
                n_proteins=len(names), column_info=dict(protein_names=names, condition_names=labels))
    clustering = MCF7SignalingHMMClustering(n_components=2, random_state=seed)
    _, features, metadata, lengths = clustering.fit_hmm(data, n_key_proteins=30)
    if lengths is None or list(lengths) != [nt - 1] * nc:
        raise ValueError("HMM fit failed or the sequence lengths changed")
    valid = ti > 0
    indices = [r["original_idx"] for r in metadata["sample_info"]]
    np.testing.assert_array_equal(indices, np.flatnonzero(valid))
    gamma = np.full((nc * nt, 2), .5)
    gamma[valid] = clustering.model.predict_proba(features, lengths=lengths)
    score = -1 / np.log(np.clip(np.diag(clustering.model.transmat_), 1e-6, .9999))
    score /= score.max()
    score[score.argmax()] *= 7
    weight = (gamma / (gamma.sum(1, keepdims=True) + 1e-10)) @ score
    weight /= weight.mean() + 1e-8
    weight = weight ** 7
    weight /= weight.mean() + 1e-8
    return weight, gamma, clustering.model.transmat_


def fit_student(x, y, features, weights, gamma, epochs, seed):
    torch.manual_seed(seed)
    student = ResidualMLP(input_size=13, output_size=41, hidden_dim=128, num_blocks=1)
    loss_fn = PAKDLoss(128, 128, True, .7, .3, .01, 1.)
    dataset = TensorDataset(*(torch.as_tensor(a, dtype=torch.float32)
                              for a in (x, y, features, weights, gamma)))
    loader = DataLoader(dataset, batch_size=64, shuffle=True,
                        generator=torch.Generator().manual_seed(seed + 2000))
    opt = torch.optim.Adam(list(student.parameters()) + list(loss_fn.parameters()),
                           lr=.01, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=20)
    history = []
    for epoch in range(epochs):
        student.train()
        total = 0.
        for bx, by, bh, bw, bg in loader:
            loss = loss_fn(student(bx), by, student.get_hidden_representation(bx), bh, bw, bg)[0]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Student loss")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.)
            opt.step()
            total += float(loss.detach())
        history.append(total / len(loader))
        schedule.step(history[-1])
    return student, loss_fn.projection, history


def train_pair(x, y, names, vectors, labels, seed, quick, out):
    """Fit both networks and return signed predictions at the observation times."""
    torch.use_deterministic_algorithms(True)
    knots = np.unique(x[:, -1]).astype(float)
    times = np.interp(np.arange(97) / 16, np.arange(7), knots)
    queries = np.column_stack([np.repeat(vectors, len(times), axis=0),
                               np.tile(times, len(vectors))]).astype(np.float32)
    teacher, teacher_loss = fit_teacher(x, y, 1 if quick else 2000, seed)
    targets = np.maximum(predict(teacher, queries), 0.)
    features = predict(teacher, queries, hidden=True)
    weight, gamma, transition = phase_weights(queries, targets, names, vectors, labels, times, seed)
    student, projection, student_loss = fit_student(queries, targets, features, weight, gamma,
                                                   1 if quick else 500, seed)
    predictions = np.maximum(predict(student, queries), 0.)
    torch.save(teacher.state_dict(), out / "teacher.pt")
    torch.save(student.state_dict(), out / "student.pt")
    torch.save(projection.state_dict(), out / "projection.pt")
    np.savez_compressed(out / "training.npz", transition=transition, gamma=gamma, weights=weight,
                        teacher_loss=teacher_loss, student_loss=student_loss, seed=seed)
    np.savez_compressed(out / "dense_predictions.npz", time_points=times, condition_names=labels,
                        protein_names=names, teacher_dense_clipped=targets.reshape(36, 97, 41),
                        student_dense_clipped=predictions.reshape(36, 97, 41))
    return {"teacher": predict(teacher, x), "student": predict(student, x)}
