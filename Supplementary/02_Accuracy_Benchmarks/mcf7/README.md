# MCF7 accuracy in Table 2

Run the commands from this directory with the repository dependencies installed. Choose a fresh output location for each experiment.

```bash
python run_hpn_repeats.py --quick --out results
python run_hpn_repeats.py --out results
```

The first command checks all three seeds with one Teacher epoch and one Student epoch in `results/smoke`. The second trains seeds 42, 142 and 242 independently and writes `metrics.csv`, `summary.csv` and a directory for each seed. Pass `--seed 42` to run one seed and read its individual `seed_42/metrics.csv`.

The default input is [MD_MCF7_main.csv](../../../HPN-DREAM/experimental/MIDAS/MD_MCF7_main.csv). Use `--midas PATH` for a copy of that file. The 312 rows contain 13 inputs and 41 antibody readouts. For each training seed the script rebuilds the original 36-condition, 97-time grid from the distinct treatment vectors and 16 equal subintervals between consecutive measurement times.

- The Teacher uses three residual blocks, up to 2,000 epochs and a patience of 300 epochs. Training MSE determines the checkpoint.
- The two-state diagonal Gaussian HMM uses the original 30-readout feature selection and initialization settings. The warning about overwritten HMM initialization parameters reflects the original `init_params` setting. The first time in every sequence gets equal phase probabilities.
- The Student uses one residual block and 500 epochs. The output and hidden-feature coefficients are 0.7 and 0.3. The pair penalty coefficient is 0.01. Phase emphasis and power both equal 7.

The metrics compare signed predictions with all recorded training values. The full window uses 312 rows. The late window uses 120 rows at or after 60 minutes. RMSE weights each recorded value equally. NRMSE divides each readout error by that readout's population standard deviation over all training rows before pooling. The reported sample SD measures variation across training seeds. The table assesses fit to observations.

[Network analysis](../../06_Network_Analysis/) uses the same neural training functions with a fixed seed, perturbed observations and a different condition ordering.
