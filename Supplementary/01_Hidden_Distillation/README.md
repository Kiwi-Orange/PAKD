# Hidden-feature matching · Figure S1

Run from the repository root with the extracted Source Data.

```bash
H=Supplementary/01_Hidden_Distillation
python "$H/verify.py" --data Source_Data --out _outputs/hidden
python "$H/plot_s1.py" --data Source_Data --out _outputs/hidden
python "$H/score.py"
```

The first command reconstructs errors for 50 test conditions from Fig. 2, the paired scores in S1d,e and the cutoff histogram in S1f. Panels a–c follow the original sequence-order pairing of test cases and cutoffs. The cutoffs come from different initial conditions. The second command renders all six panels. The third computes S1d,e directly from the six final student state dictionaries, the shared teacher and the test windows. It runs independently of the published error tables.

## Paired experiment

```bash
python "$H/train.py" --seeds 42 --smoke
python "$H/train.py"
python "$H/score.py" --weights _outputs/hidden/full --out _outputs/hidden/refit
```

The short run checks both arms on a subset for two epochs. The full command trains seeds 42, 43 and 44 for 300 epochs per arm using a common frozen teacher and HMM. The paired students start with identical parameters and use the same minibatches. The control replays the full model's learning rates. The output coefficient stays at 0.7 and the pair penalty at 0.01. The feature coefficient changes from 0.3 to zero. Both arms have the same one-block student architecture.

| Metric | Full PAKD | Feature coefficient zero |
|---|---:|---:|
| Relative feature RMSE, new conditions (%) | 1.987 | 4.486 |
| Product RMSE, 24 Table 2 conditions | 3.054 | 3.197 |
| Product RMSE, 256 new conditions | 2.075 | 2.246 |

Each cell is the arithmetic mean of three seed scores. A separate ridge readout for each trained student estimates the final teacher features. The fit uses 50 calibration conditions, standardized student features, a slope penalty of 0.000001 and an unpenalized intercept. The denominator uses a constant predictor equal to the calibration mean of each teacher feature. Product RMSE uses the original student output layer. A seed's product RMSE gives equal weight to each condition and then takes a single square root. All three seeds improve feature recovery. Product errors vary by seed.

`inputs/windows.npz` stores the fit and test grids, the 1% total-QSSA boundaries and the numerical product reference for 256 unseen conditions. The scoring window starts strictly after each boundary. The second cohort shares [the Table 2 reference](../02_Accuracy_Benchmarks/mm/eval_common.npz). The six `.pt` files contain only student weights. The paired experiment has its own training budget and differs from the benchmark models in Table 2.
