"""Explicit, conservative two-state MM neural flux field for the pilot.

This is a structured extension, not the original trajectory-map Student.
Known stoichiometry and P'=C are imposed. Effective association and total
complex-loss rates are learned, with no explicit rate cap or spectral penalty.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class FluxStudent(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(4, 128)
        self.output = nn.Linear(128, 2)
        self.double()
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.constant_(self.output.bias, float(np.log(np.expm1(0.1))))

    def forward(self, inputs):
        logits = self.output(torch.tanh(self.hidden(inputs)))
        association = 100.0 * F.softplus(logits[:, 0])
        loss_rate = 1.0 + 10.0 * F.softplus(logits[:, 1])
        et = inputs[:, 2] * 250.0 + 750.0
        st = inputs[:, 3] * 250.0 + 750.0
        minimum = torch.minimum(et, st)
        c, p = minimum * inputs[:, 0], st * inputs[:, 1]
        dc = association * (et - c) * (st - c - p) - loss_rate * c
        return torch.stack((dc / minimum, c / st), dim=1)


def export_state(model):
    return {
        name: value.detach().cpu().numpy().copy()
        for name, value in (
            ("W1", model.hidden.weight),
            ("b1", model.hidden.bias),
            ("W2", model.output.weight),
            ("b2", model.output.bias),
        )
    }
