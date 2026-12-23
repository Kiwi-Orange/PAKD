# Fisher–KPP · Table 2

Run from the repository root. Choose a new output directory to start a fresh experiment.

```bash
python Supplementary/02_Accuracy_Benchmarks/fisher/train.py --smoke --seed 42
python Supplementary/02_Accuracy_Benchmarks/fisher/train.py
```

The first command runs one epoch per model. The second runs the full CPU protocol with three seeds, 4,000 teacher epochs, 5,000 queries, a two-state Gaussian HMM and 1,000 student epochs per seed. The numerical reference compares Radau and BDF for the same 100 interior nodes. The script saves checkpoints, predictions and metrics below `_outputs/fisher/`, separating `smoke` and `full`. Use `macro_rmse` and `full_rmse` for Table 2. The macro window starts at 0.21.
