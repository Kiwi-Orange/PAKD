"""CPU Student updates shared by S8d and S10. Each call resets paired randomness."""

import numpy as np
import torch
from torch import nn


def importance(times, gamma, transition, arm):
    if arm == "uniform":
        return np.ones(len(times))
    if arm == "log":
        v = np.log10(times)
        w = 0.01 + (v - v.min()) / np.ptp(v)
        return w / w.mean()
    if arm != "hmm":
        raise ValueError(arm)
    duration = -1 / np.log(np.clip(np.diag(transition), 1e-6, 0.9999))
    relative = duration / duration.max()
    relative[np.argmax(relative)] *= 7.0
    w = (gamma / (gamma.sum(1, keepdims=True) + 1e-10)) @ relative
    w /= w.mean() + 1e-8
    w **= 7.0
    return w / (w.mean() + 1e-8)


def train(network, mode, seed, x, target, teacher_hidden, gamma, weights, eval_x, budget, path):
    """MM uses a fixed update count. POLLU uses complete epochs."""
    torch.manual_seed(seed)
    mm = mode == "mm"
    student = network(
        input_size=x.shape[1], output_size=target.shape[1], hidden_dim=128, num_blocks=1, dropout=0.0
    )
    parameters = list(student.parameters())
    if weights is not None:
        projection = nn.Linear(128, 128)
        parameters += list(projection.parameters())
        teacher_hidden = torch.as_tensor(teacher_hidden, dtype=torch.float32)
        w = torch.as_tensor(weights, dtype=torch.float32)
        gamma = torch.as_tensor(gamma, dtype=torch.float32)
        k = gamma.shape[1]
        entropy = (
            -(gamma * torch.log(gamma + 1e-10)).sum(1) / np.log(k) if k > 1 else torch.zeros(len(gamma))
        )
    x, target = torch.from_numpy(x), torch.from_numpy(target)
    optimizer = torch.optim.Adam(parameters, lr=0.01, weight_decay=1e-5)
    rng = torch.Generator().manual_seed(seed + (20000 if mode == "pollu" else 10000))
    if mm:
        batches = torch.randint(len(x), (budget, 512), generator=rng)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=budget, eta_min=1e-5)
    elif mode in ("states", "table"):
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=20)
    elif mode != "pollu":
        raise ValueError(mode)
    history = []
    for step in range(budget):
        if mode == "pollu":
            frac = step / max(1, budget - 1)
            optimizer.param_groups[0]["lr"] = 1e-5 + 0.5 * (0.01 - 1e-5) * (1 + np.cos(np.pi * frac))
        order = [batches[step]] if mm else torch.randperm(len(x), generator=rng).split(64)
        total = 0.0
        for idx in order:
            optimizer.zero_grad(set_to_none=True)
            if mm:
                output = student(x[idx])
                if weights is not None:
                    h = student.get_hidden_representation(x[idx])
            else:
                h = student.get_hidden_representation(x[idx])
                output = student.output_proj(h)
            delta = (output - target[idx]) ** 2
            if weights is None:
                loss = delta.mean()
            else:
                out = (delta.mean(1) * w[idx]).mean()
                feat = (((projection(h) - teacher_hidden[idx]) ** 2).mean(1) * w[idx]).mean()
                e = entropy[idx]
                pair = (
                    0.5 * (e[:-1] + e[1:]) * torch.linalg.vector_norm(output[1:] - output[:-1], dim=1)
                ).mean()
                loss = 0.7 * out + 0.3 * feat + 0.01 * pair
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        history.append(total / len(order))
        if mm:
            cosine.step()
        elif mode in ("states", "table"):
            plateau.step(history[-1])
    torch.save(
        dict(
            model_state_dict=student.state_dict(),
            seed=seed,
            loss=history,
            projection_state_dict=projection.state_dict() if weights is not None else None,
        ),
        path,
    )
    student.eval()
    with torch.no_grad():
        return student(torch.from_numpy(eval_x)).numpy()
