# SIR with a prescribed transmission rate · Figure S17

The initial fractions are $(S,I,R)=(0.99,0.01,0)$. Transmission follows $\beta(t)=0.15+0.45\exp(-t/5)$ per day, with recovery rate $0.1$ per day. The experiment tests interpolation in time at this one initial condition and forcing profile.

Run from the repository root. Use a new output folder for each training run.

```bash
# Verify all panels directly from the supplied time series.
python Supplementary/07_Time_Varying_SIR/verify.py --data Source_Data --out results/sir-check

# Exercise both training stages for two epochs and fit the HMM once.
python Supplementary/07_Time_Varying_SIR/train.py --smoke --out results/sir-smoke

# Retrain the complete pipeline for each of the three seeds.
python Supplementary/07_Time_Varying_SIR/train.py --out results/sir-full
```

The full run uses `protocol.json` and the residual network, dataset and distillation loss from `MMReaction`. DOP853 generates the reference and Radau checks it. A teacher fits 80 observations with 20 held out. Its 5,000 time queries yield 4,999 feature vectors for a two-state Gaussian HMM with diagonal covariances. Training selects the student checkpoint on a separate set of teacher queries. The output includes both checkpoints, training histories, HMM parameters, predictions and per-run errors.

The verification script checks all 3,200 midpoint samples and the mean curves across seeds. At day 15 and later it computes RMSE from the raw fractions over 2,900 times, then reports the mean and sample SD across runs. The pooled metric averages squared errors across compartments before taking the square root. For the full run, compare `e_RMSE_by_run.csv` to its counterpart under `Source_Data/Fig_S17` by method, seed and species. Training results can depend on the numerical libraries and hardware.
