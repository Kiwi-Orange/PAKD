"""Re-evaluate the archived MM teacher and student without display clipping."""

import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

MM = Path(__file__).resolve().parents[2] / "MMReaction"
sys.path.insert(0, str(MM))
from models import ResidualMLP

# These checkpoints contain Python objects for the two fitted scalers.
CHECKPOINTS = {
    "teacher": (
        "ResidualMLP_ResidualMLP_multi_50cond_normalized_best.pt",
        "66dee34d1f47d0e120de0adaa705206dbc1db9d7ce97dcd6bf2993804d3f3a16",
    ),
    "student": (
        "students/student_PAKD_ResidualMLP_from_kd_complete_multiple_50_conditions_blocks1_wp7.0_lasthidden.pt",
        "5e146af3ac1c7ad0c4bc6a6802784060ecaeeed223a7512f66278d5d8bd8c69c",
    ),
}


def infer(conditions):
    """Apply the saved preprocessing on the original 1,001-node time grid."""
    torch.set_num_threads(1)
    t = np.geomspace(1e-8, 100.0, 1001)
    out = {}
    for method, (filename, digest) in CHECKPOINTS.items():
        path = MM / "models" / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Unexpected model file {filename}. Restore the archived checkpoint."
            )
        ck = torch.load(path, map_location="cpu", weights_only=False)
        args = ck.get("training_args", {})
        if not isinstance(args, dict):
            args = vars(args)
        blocks = (
            ck.get("num_blocks", args.get("student_num_blocks", 1))
            if method == "student"
            else ck.get("num_layers", 3)
        )
        net = ResidualMLP(
            input_size=5,
            output_size=4,
            hidden_dim=ck.get("hidden_dim", 128),
            num_blocks=blocks,
            dropout=ck.get("dropout", 0.0),
        )
        net.load_state_dict(ck["model_state_dict"])
        net.eval()
        predictions = []
        for initial in conditions:
            x = np.zeros((len(t), 5), dtype=np.float32)
            x[:, 0] = t
            x[:, 1:] = initial
            x[:, 0] = np.log10(x[:, 0] + 1e-12)
            x = ck["X_scaler"].transform(x)
            with torch.no_grad():
                y = net(torch.tensor(x, dtype=torch.float32)).numpy()
            predictions.append(ck["y_scaler"].inverse_transform(y))
        out[method] = np.stack(predictions)
        assert np.isfinite(out[method]).all()
    return t, out
