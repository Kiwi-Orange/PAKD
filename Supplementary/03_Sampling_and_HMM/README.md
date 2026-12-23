# Query density and HMM sensitivity · Figures S8–S9

Run from the repository root with `DATA` set to the extracted `Source_Data` directory. The first command only needs the CSV files.

```bash
HMM=Supplementary/03_Sampling_and_HMM
python "$HMM/verify.py" --data "$DATA" --out results/hmm/check
```

The check rebuilds the plotted values and summaries, compares them with the published tables and writes two diagnostic figures. It uses the archived per-condition errors for S8a, boundary times for S8b,e, likelihoods for S8c, per-seed scores for S8d and the 30 fitted-grid summaries and weight curves for S9. The plots use a compact layout.

| Panel | Quantity | Aggregation |
| --- | --- | --- |
| S8a | MM slow-window NRMSE | RMS over 50 conditions, then mean and sample SD over ten repeats |
| S8b | MM absolute log10 boundary error | Mean over conditions per repeat. Stability is the median within-condition SD of log10 times |
| S8c | POLLU BIC | Lowest valid score per state count. The archive retains all 100 attempts, including 14 invalid fits |
| S8d | POLLU NRMSE from 0.0001 s | Three paired Student seeds per selected HMM |
| S8e | POLLU absolute log10 boundary error | Median and quartiles over HMM initializations. K = 1 has no transition |
| S9 | Timing, occupancy and weights | Three paired fits per grid, with the baseline shared across comparisons |

## Refit the MM density study

```bash
for r in {1..10}; do
  python "$HMM/train_mm.py" --data "$DATA" --out results/hmm/mm --repeat "$r"
done
```

Each repeat trains one Teacher on ten observations per initial condition for 60,000 updates. Each of the six query grids gets a two-state HMM and a fresh Student trained for 20,000 updates. The HMM uses separate sequence lengths and the corrected slow-state posterior. The first sampled probability of at least 0.5 defines the boundary. The ten observed times anchor within-trajectory pairs. The code reads independent physical cutoffs, scales and evaluation trajectories from S8. It saves models, training histories, posterior weights and per-condition scores. Each repeat requires a new output directory to prevent reuse across training budgets.

For a short execution test, use a fresh output path and add `--queries 10 20 --teacher-steps 50 --student-steps 3`. A short Teacher fit can produce degenerate state assignments.

## Refit the POLLU controls

```bash
python "$HMM/refit_pollu.py" states --data "$DATA" --out results/hmm/states --epochs 1000
python "$HMM/refit_pollu.py" grids --data "$DATA" --out results/hmm/grids
```

The state-count study uses the archived 5,000-point Teacher trajectory and 4,999 standardized 22-dimensional feature vectors. The diagonal HMM has `K² − 1 + 44K` free parameters. Each restart uses absolute likelihood-change tolerance 0.0001 and a 1,000-iteration limit. For K = 1–4 the best valid fit provides the training weights. Omit `--epochs` for HMM fitting alone. The Student stage shares [the training loop](../04_Weight_Ablation/controls.py) and uses a plateau scheduler. At K = 1 the entropy term is zero.

The numerical reference fixes the fast subspace from the initial scaled Jacobian and finds the last downcrossing of 1% of the initial projected speed. The cutoff labels fitted HMM states for evaluation only. S8e takes the final sustained crossing of 0.5 with interpolation in log time.

The grid study re-queries the saved POLLU Teacher. Each seed reuses one initialization across ten grids. Feature selection and scaling stay fixed. The late state has the larger posterior mean log time. Early occupancy integrates the log-time interpolant in physical time over 0.1 µs to 1 ms. Terminal visits are right-censored. The stored weights use native-grid normalization before interpolation.

For a short test, add `--seeds 42 --max-k 2 --epochs 1 --student-seeds 42` to the state-count command, replacing its epoch setting. Fresh fits may vary with numerical libraries. Use trusted repository checkpoints only.
