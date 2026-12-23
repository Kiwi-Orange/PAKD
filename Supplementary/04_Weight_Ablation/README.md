# Student weighting controls · Figure S10

Run from the repository root with `DATA` set to the extracted `Source_Data` directory.

```bash
ABL=Supplementary/04_Weight_Ablation
python "$ABL/verify.py" --data "$DATA" --out results/weights/check
```

The check writes a six-panel plot and three CSV files. It reconstructs MM means, sample SDs, slow RMSEs and early net changes from signed predictions. For POLLU it pools squared errors independently by time and by species and checks four windows. The published POLLU tables contain squared-error sums. They cannot recover signed trajectories.

## Refit Students

```bash
python "$ABL/retrain.py" mm --data "$DATA" --out results/weights/mm
python "$ABL/retrain.py" pollu --data "$DATA" --out results/weights/pollu
```

The defaults use seeds 42, 142 and 242. Each arm saves its model and signed predictions. Training outputs go to the specified folder. Use a fresh folder for each configuration. A quick execution test uses `--seeds 42 --budget 2`. The budget counts updates for MM and epochs for POLLU.

| Arm | Supervision | Query weight |
| --- | --- | --- |
| hmm | Teacher output and projected hidden features | HMM persistence with emphasis and power both 7 |
| log | Same Teacher targets | 0.01 plus rescaled log10 time, normalized to unit mean |
| uniform | Same Teacher targets | One |
| direct_truth | Standardized numerical solution | Unweighted output MSE |

All three distillation arms retain the same entropy-weighted pair penalty. Direct truth also changes the targets and removes hidden matching and the pair term. All arms within a seed share Student initialization and minibatch order.

- **MM** uses the repository Teacher and `MMReaction/data/kd/teacher_queries.npz`. The training subset spans 50 initial conditions and 1,000 times per condition. Each Student receives 10,000 updates with replacement and a cosine schedule. The displayed condition is evaluated at 1,001 independent times. The slow window contains 578 points. The endpoint comparison focuses on E, S and ES because the early reference change in P is small.
- **POLLU** uses three frozen Teacher states and their numerical HMM posteriors and transition matrices in `pollu_teacher_*.npz`. These compact arrays preserve the paired inputs from the [accuracy study](../02_Accuracy_Benchmarks/pollu/). Scalers are fitted to the original training observations. Teacher targets and features are recomputed. Each arm uses 1,000 epochs with a shared cosine schedule. The slow score pools 20 species and 2,499 evaluation times from 0.0001 s onward. [The POLLU equations](../03_Sampling_and_HMM/pollu_reference.py) provide the direct-truth labels.

The archived check and training commands are independent. Use the former for exact table comparisons. Retraining may vary with numerical libraries. Load only trusted model checkpoints.
